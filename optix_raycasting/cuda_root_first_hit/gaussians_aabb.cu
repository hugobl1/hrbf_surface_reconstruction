#include <optix.h>
#include "vec_math.h"
#include "gaussians_aabb.h"

extern "C" { __constant__ Params params; }

extern "C" __global__ void __intersection__gaussian() {
    const auto* data = reinterpret_cast<sphere::SphereHitGroupData*>(optixGetSbtDataPointer());
    const unsigned int i = optixGetPrimitiveIndex();
    const float3 o = optixGetWorldRayOrigin() - data->positions[i];
    const float3 d = optixGetWorldRayDirection();
    const float radius = 3.0f * data->radii[i];
    const float b = dot(o, d);
    const float c = dot(o, o) - radius * radius;
    const float disc = b * b - c;
    if (disc <= 1e-7f) return;
    const float s = sqrtf(disc);
    const float near_t = -b - s;
    const float far_t = -b + s;
    const float report_t = fmaxf(optixGetRayTmin(), near_t);
    if (report_t <= fminf(optixGetRayTmax(), far_t)) optixReportIntersection(report_t, 0);
}

static __forceinline__ __device__ float eval_field(unsigned int ray, unsigned int count, float3 x) {
    float f = 0.5f;
    for (unsigned int k=0; k<count; ++k) {
        const int i = params.hit_prim_idx[ray * params.max_prim_slice + k];
        const float3 delta = x - params.positions[i];
        const float r = params.radii[i];
        const float distance_squared = dot(delta, delta);
        if (distance_squared > 9.0f * r * r) continue;
        const float w = expf(-distance_squared/(2.0f*r*r))/(2.0f*PI);
        const float3 beta = params.factor_b[i] * params.normals[i];
        f += w * (params.factor_a[i] + dot(beta,delta)/r);
    }
    return f;
}

static __forceinline__ __device__ bool refine(unsigned int ray, unsigned int count,
        float3 o, float3 d, float lo, float hi, float flo, float& root_t, float& residual) {
    for (int it=0; it<20; ++it) {
        const float mid=0.5f*(lo+hi); const float fm=eval_field(ray,count,o+d*mid);
        if (flo*fm<=0.0f) hi=mid; else {lo=mid; flo=fm;}
    }
    root_t=0.5f*(lo+hi); residual=fabsf(eval_field(ray,count,o+d*root_t));
    return residual <= params.residual_tolerance;
}

extern "C" __global__ void __raygen__rg() {
    const unsigned int ray=optixGetLaunchIndex().x;
    if(ray>=params.ray_count) return;
    const float3 o=params.ray_origins[ray], d=params.ray_directions[ray];
    const float3 av=(params.bbox_min-o)/d, bv=(params.bbox_max-o)/d;
    const float3 mn=fminf(av,bv), mx=fmaxf(av,bv);
    float tenter=fmaxf(0.0f,fmaxf(mn.x,fmaxf(mn.y,mn.z)));
    const float texit=fminf(mx.x,fminf(mx.y,mx.z));
    params.valid[ray]=0u; params.root_t[ray]=0.0f; params.residuals[ray]=1e30f;
    if(tenter>=texit) return;
    unsigned int first=0;
    optixTrace(params.handle,o,d,tenter,texit,0.0f,OptixVisibilityMask(1),OPTIX_RAY_FLAG_NONE,0,2,0,first);
    if(__int_as_float(first)==-1.0f) return;
    float tbuffer=__int_as_float(first);
    float transmittance=1.0f;
    while(tbuffer<texit) {
        float dt_dist=fmaxf(tbuffer/1024.0f,DT);
        float dt=fminf(dt_dist*powf(transmittance,-0.33f),4.0f*DT);
        const float slab=dt*BUFFER_SIZE, slab_end=fminf(tbuffer+slab,texit);
        unsigned int count=0;
        optixTrace(params.handle,o,d,tbuffer,slab_end,0.0f,OptixVisibilityMask(1),OPTIX_RAY_FLAG_NONE,1,2,1,count);
        if(count==0) {
            unsigned int next=0;
            optixTrace(params.handle,o,d,slab_end,texit,0.0f,OptixVisibilityMask(1),OPTIX_RAY_FLAG_NONE,0,2,0,next);
            if(__int_as_float(next)==-1.0f) break;
            tbuffer=__int_as_float(next); continue;
        }
        float previous_t=tbuffer;
        float previous_f=eval_field(ray,count,o+d*previous_t);
        for(int sample=1; sample<=BUFFER_SIZE; ++sample) {
            const float current_t=(sample==BUFFER_SIZE)?slab_end:fminf(tbuffer+dt*sample,slab_end);
            const float current_f=eval_field(ray,count,o+d*current_t);
            if(previous_f==0.0f || previous_f*current_f<=0.0f) {
                float rt,res;
                if(previous_f==0.0f) {rt=previous_t;res=0.0f;}
                else if(!refine(ray,count,o,d,previous_t,current_t,previous_f,rt,res)) {previous_t=current_t;previous_f=current_f;continue;}
                params.roots[ray]=o+d*rt; params.root_t[ray]=rt; params.residuals[ray]=res; params.valid[ray]=1u; return;
            }
            const float vp=1.0f/(1.0f+expf(-params.global_scale*previous_f));
            const float vc=1.0f/(1.0f+expf(-params.global_scale*current_f));
            transmittance*=1.0f-(1.0f-fminf(vp,vc)/(fmaxf(vp,vc)+1e-7f));
            previous_t=current_t; previous_f=current_f;
        }
        tbuffer=slab_end;
    }
}

extern "C" __global__ void __miss__ms_ah() {}
extern "C" __global__ void __miss__ms_ch() {optixSetPayload_0(__float_as_int(-1.0f));}
extern "C" __global__ void __closesthit__ch() {optixSetPayload_0(__float_as_int(optixGetRayTmax()));}
extern "C" __global__ void __anyhit__ah() {
    unsigned int count=optixGetPayload_0(); const unsigned int ray=optixGetLaunchIndex().x;
    if(count>=params.max_prim_slice){params.overflow[ray]=1u;optixTerminateRay();return;}
    params.hit_prim_idx[ray*params.max_prim_slice+count]=optixGetPrimitiveIndex();
    optixSetPayload_0(count+1); optixIgnoreIntersection();
}
