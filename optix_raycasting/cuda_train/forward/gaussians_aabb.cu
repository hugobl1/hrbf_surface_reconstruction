#include <optix.h>

#include "vec_math.h"
#include "helpers.h"
#include "gaussians_aabb.h"
#include "radiance.h"

#define float3_as_ints( u ) float_as_int( u.x ), float_as_int( u.y ), float_as_int( u.z )

#define PI 3.14159265358979323846f
#ifdef HERMITE_ZERO_ALPHA_EPS_GRAD_CHECK
#define ALPHA_DENOM_EPSILON 0.0f
#else
#define ALPHA_DENOM_EPSILON 1e-7f
#endif

static __forceinline__ __device__ float gaussianWeight(
    const float squared_distance, const float radius)
{
#ifdef HARD_SUPPORT_3R
    // Paper, Eq. 19: truncate the Gaussian beyond 3r (tau = 9).
    if (squared_distance > 9.0f * radius * radius) return 0.0f;
#endif
    return expf(-squared_distance / (2.0f * radius * radius)) / (2.0f * PI);
}


__forceinline__ __device__ void quaternion_to_matrix(const float4& q, float3& col0, float3& col1, float3& col2){
	float r = q.x;
	float i = q.y;
	float j = q.z;
	float k = q.w;
    col0=make_float3(1.0f-2.0f*(j*j+k*k),
                    2.f * (i * j + r * k),
                    2.f * (i * k - r * j));
    col1=make_float3(2.f * (i * j - r * k),
                    1.0f-2.0f*(i*i+k*k),
                    2.f * (j * k + r * i));
    col2=make_float3(2.f * (i * k + r * j),
                    2.f * (j * k - r * i),
                    1.0f-2.0f*(i*i+j*j));
}

extern "C" {
__constant__ Params params;
}


extern "C" __global__ void __intersection__gaussian()
{
    const sphere::SphereHitGroupData* hit_group_data = reinterpret_cast<sphere::SphereHitGroupData*>( optixGetSbtDataPointer() );

    const unsigned int primitive_index = optixGetPrimitiveIndex();

    const float3 ray_origin = optixGetWorldRayOrigin();
    const float3 ray_direction  = optixGetWorldRayDirection();
    const float  ray_tmin = optixGetRayTmin();
    const float  ray_tmax = optixGetRayTmax();

    const float3 gaussian_positions = hit_group_data->positions[primitive_index];
    float radii=(hit_group_data->radii[primitive_index])*3.0f;

    float inv_radii=1.0f/radii;

    const float3 O      = ray_origin - gaussian_positions;
    const float3 O_ellipsis=O*inv_radii;
    const float3 dir_ellipsis=ray_direction*inv_radii;
    const float  l      = 1.0f / length( dir_ellipsis );
    const float3 D_ellipsis      = dir_ellipsis * l;
    float b    = -dot( O_ellipsis, D_ellipsis );
    float c    = dot( O_ellipsis, O_ellipsis ) - 1 ;
    float dists_projection_point_squared=(dot(O_ellipsis+b*D_ellipsis,O_ellipsis+b*D_ellipsis));
    float disc = 1-dists_projection_point_squared;
    
    if( disc > 1e-7f )
    {
        float sdisc        = sqrtf( disc );
        int sign_b = (b>0)?1:-1;
        float q= b+sign_b*sdisc;
        float root1        = (c/q)*l;
        float root2        = q*l;

        float min_t= fmaxf(ray_tmin,root1);
        float max_t= fminf(ray_tmax,root2);

        if ((min_t<=max_t)){
            optixReportIntersection( min_t,0);
        }

    }
}


static __forceinline__ __device__ void computeRay( const uint3 idx, float3& origin, float3& direction)
{  
    float idx_x, idx_y;
    idx_x = (idx.x+0.5f)/params.image_width;
    idx_y = (idx.y+0.5f)/params.image_height;

    const float3 U = params.cam_u;
    const float3 V = params.cam_v;
    const float3 W = params.cam_w;
    
    const float2 pixel_idx = 2.0f * (make_float2(idx_x, idx_y) - make_float2(params.principal_point_x, params.principal_point_y));

    const float2 cam_tan_half_fov=make_float2(params.cam_tan_half_fovx,params.cam_tan_half_fovy);
    const float2 d = pixel_idx * cam_tan_half_fov;
    origin    = params.cam_eye;
    direction = normalize( d.x * U + d.y * V + W );
}

static __forceinline__ __device__ void computeBufferForward(const unsigned int idx_ray, const unsigned int p0, const float tbuffer,
        const float3 ray_origin, const float3 ray_direction,const float dt,
        float* buffer)
    {
        for (int prim_iter=0;prim_iter<p0; prim_iter++){
            int primitive_index= params.hit_prim_idx[idx_ray * params.max_prim_slice + prim_iter];       
            const float3 gaussian_pos=params.positions[primitive_index];
            const float factor_a=params.factor_a[primitive_index];

            float radii=params.radii[primitive_index];
            float inv_radii=1.0f/radii;

            const float factor_b=params.factor_b[primitive_index];
            float3 normal_vec=params.normals[primitive_index];
            float3 beta_vec=factor_b*normal_vec;
            const float rho = radianceFactor(factor_a, factor_b);
            float3 gaussian_color = make_float3(params.color_features[primitive_index*3],params.color_features[primitive_index*3+1],params.color_features[primitive_index*3+2]);
            
            float3 xhit_xgauss=(ray_origin+ray_direction*(tbuffer))-gaussian_pos;
            for (int index_buffer=0; index_buffer<BUFFER_SIZE+1; index_buffer++){
                float gaussian_weight=gaussianWeight(dot(xhit_xgauss,xhit_xgauss), radii);
                float f_xhit=gaussian_weight*(factor_a+dot(beta_vec,xhit_xgauss)*inv_radii);
                if (gaussian_weight > 0.0f) {
                    buffer[index_buffer*5]+=f_xhit;
                    buffer[index_buffer*5+1]+=gaussian_color.x*gaussian_weight*rho;
                    buffer[index_buffer*5+2]+=gaussian_color.y*gaussian_weight*rho;
                    buffer[index_buffer*5+3]+=gaussian_color.z*gaussian_weight*rho;
                    buffer[index_buffer*5+4]+=gaussian_weight*rho;
                }
                xhit_xgauss+=ray_direction*dt;
            }
        }
}

static __forceinline__ __device__ void colorBlending(const unsigned int idx_ray, const unsigned int p0, const float tbuffer,
    const float3 ray_origin, const float3 ray_direction, const float dt,
    float* buffer,float3 &ray_color, float &transmittance, float &entropy, float &entropy_pg1)
{
    computeBufferForward( idx_ray, p0, tbuffer, 
        ray_origin, ray_direction, dt,
        buffer);
    for(int index_buffer=0; index_buffer<BUFFER_SIZE; index_buffer++){
        float total_weight_prev=buffer[index_buffer*5+4];
        float total_weight_next=buffer[(index_buffer+1)*5+4];
        // The 3r spatial support is the sole activation rule. The accumulated
        // radiance weight is only tested against zero for safe normalization.
        bool valid_color_prev = total_weight_prev > 0.0f;
        bool valid_color_next = total_weight_next > 0.0f;
        if ((!valid_color_prev)&&(!valid_color_next)){
            continue;
        }

        float buffer_implicit_prev=0.5f+buffer[index_buffer*5+0];
        float buffer_implicit_next=0.5f+buffer[(index_buffer+1)*5+0];

        float vacancy_prev=1.0f/(1.0f+expf(-params.global_scale*buffer_implicit_prev));
        float vacancy_next=1.0f/(1.0f+expf(-params.global_scale*buffer_implicit_next));

        float alpha=1.0f-(min(vacancy_prev,vacancy_next)/(max(vacancy_prev,vacancy_next)+ALPHA_DENOM_EPSILON));
        float p=transmittance*alpha;
        if (p > 1e-12f) {
            float log_p=logf(p);
            entropy-=p*log_p;
            entropy_pg1+=p*(log_p+1.0f);
        }

        float3 interval_color = make_float3(0.0f);
        float interval_color_weight = 0.0f;
        if (valid_color_prev){
            interval_color += make_float3(buffer[index_buffer*5+1],buffer[index_buffer*5+2],buffer[index_buffer*5+3]) / total_weight_prev;
            interval_color_weight += 1.0f;
        }
        if (valid_color_next){
            interval_color += make_float3(buffer[(index_buffer+1)*5+1],buffer[(index_buffer+1)*5+2],buffer[(index_buffer+1)*5+3]) / total_weight_next;
            interval_color_weight += 1.0f;
        }
        ray_color += transmittance * alpha * (interval_color / interval_color_weight);
        transmittance *= 1.0f - alpha;
    }
}

extern "C" __global__ void __raygen__rg()
{

    const uint3 idx_ray= optixGetLaunchIndex();
    const unsigned int idx_ray_flatten = idx_ray.y * params.image_width + idx_ray.x;
    float3 ray_origin, ray_direction;
    computeRay( idx_ray, ray_origin, ray_direction );

    const float3 bbox_min = params.bbox_min;
    const float3 bbox_max = params.bbox_max;

    float3 t0,t1,tmin,tmax;
    t0 = (bbox_min - ray_origin) / ray_direction;
    t1 = (bbox_max - ray_origin) / ray_direction;
    tmin = fminf(t0, t1);
    tmax = fmaxf(t0, t1);
    float tenter=fmaxf(0.0f, fmaxf(tmin.x, fmaxf(tmin.y, tmin.z)));
    float texit=fminf(tmax.x, fminf(tmax.y, tmax.z));

    float dt = DT;
    float slab_spacing = dt*BUFFER_SIZE;

    float transmittance = 1.0f;
    float3 ray_color = make_float3(0.0f);

    unsigned  int p0;
    optixTrace(
        params.handle,
        ray_origin,
        ray_direction,
        tenter,
        texit,
        0.0f,                // rayTime
        OptixVisibilityMask( 1 ),
        OPTIX_RAY_FLAG_NONE,
        0,                   // SBT offset
        2,                   // SBT stride
        0,                   // missSBTIndex
        p0
        );
    if (__int_as_float(p0)==-1.0f){
        float3 bg_color = make_float3(1.0f, 1.0f, 1.0f);
        if (params.white_background == 0) {
            bg_color = make_float3(0.0f, 0.0f, 0.0f);
        }
        params.ray_colors[idx_ray_flatten]=bg_color;
        params.ray_transmittance[idx_ray_flatten] = 1.0f;
        params.ray_entropy[idx_ray_flatten] = 0.0f;
        params.ray_entropy_pg1[idx_ray_flatten] = 1.0f;
        return;
    }
    tenter=__int_as_float(p0);
    
    if(tenter<texit){
        float tbuffer=tenter;
        float t_min_slab;
        float t_max_slab;
        unsigned int p0=0;
        float entropy=0.0f;
        float entropy_pg1=0.0f;

        while(tbuffer<texit
#ifndef HERMITE_NO_EARLY_TERMINATION_GRAD_CHECK
              && transmittance>TRANSMITTANCE_EPSILON
#endif
        ){
        // Mixte des 2
#ifdef HERMITE_FIXED_STEP_GRAD_CHECK
        dt=DT;
#else
        float dt_dist=fmaxf(tbuffer/1024.0f,DT);
        float coeff_transmittance=pow(transmittance,-0.33f);
        dt=fminf(dt_dist*coeff_transmittance,4.0f*DT);
#endif
        slab_spacing=dt*BUFFER_SIZE;

        p0=0;

        // t_min_slab = fmaxf(tenter,tbuffer);
        // t_max_slab = fminf(texit, tbuffer + slab_spacing);
        t_min_slab = tbuffer;
        t_max_slab = tbuffer + slab_spacing;
        if(t_max_slab>tenter)
        {
        float buffer[(BUFFER_SIZE+1)*5]={0.0f};
        optixTrace(
                params.handle,
                ray_origin,
                ray_direction,
                t_min_slab,
                t_max_slab,
                0.0f,                // rayTime
                OptixVisibilityMask( 1 ),
                OPTIX_RAY_FLAG_NONE,
                1,                   // SBT offset
                2,                   // SBT stride
                1,                   // missSBTIndex
                p0
                );

        if(p0==0){
            tbuffer+=slab_spacing;
            unsigned  int next_tbuffer;
            optixTrace(
                params.handle,
                ray_origin,
                ray_direction,
                tbuffer,
                texit,
                0.0f,                // rayTime
                OptixVisibilityMask( 1 ),
                OPTIX_RAY_FLAG_NONE,
                0,                   // SBT offset
                2,                   // SBT stride
                0,                   // missSBTIndex
                next_tbuffer
                );
            if (__int_as_float(next_tbuffer)==-1.0f){
                break;
            }
            tbuffer=__int_as_float(next_tbuffer);
            continue;
        }

        colorBlending(idx_ray_flatten, p0, tbuffer,  
            ray_origin, ray_direction, dt,
            buffer,ray_color, transmittance, entropy, entropy_pg1);
        }
        tbuffer+=slab_spacing;
        }
        float3 bg_color = make_float3(1.0f, 1.0f, 1.0f);
        if (params.white_background == 0) {
            bg_color = make_float3(0.0f, 0.0f, 0.0f);
        }
        if (transmittance > 1e-12f) {
            float log_t=logf(transmittance);
            entropy-=transmittance*log_t;
            entropy_pg1+=transmittance*(log_t+1.0f);
        }
        params.ray_colors[idx_ray_flatten] = ray_color+transmittance*bg_color;
        params.ray_transmittance[idx_ray_flatten] = transmittance;
        params.ray_entropy[idx_ray_flatten] = entropy;
        params.ray_entropy_pg1[idx_ray_flatten] = entropy_pg1;
        
    }
    else{
        float3 bg_color = make_float3(1.0f, 1.0f, 1.0f);
        if (params.white_background == 0) {
            bg_color = make_float3(0.0f, 0.0f, 0.0f);
        }
        params.ray_colors[idx_ray_flatten] = bg_color;
        params.ray_transmittance[idx_ray_flatten] = 1.0f;
        params.ray_entropy[idx_ray_flatten] = 0.0f;
        params.ray_entropy_pg1[idx_ray_flatten] = 1.0f;
    }
}


extern "C" __global__ void __miss__ms_ah()
{

}


extern "C" __global__ void __anyhit__ah() {
    const unsigned int num_primitives = optixGetPayload_0();

    if (num_primitives >= params.max_prim_slice) {
        //printf("The number of spheres is greater than the maximum number of spheres per ray\n");
        atomicAdd(&(params.max_gaussians_exceeded[0]),1);
        optixTerminateRay();
        return;
    }


    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim= optixGetLaunchDimensions();
    const unsigned int idx_ray= idx.x + idx.y * dim.x;
    const unsigned int current_prim_idx = optixGetPrimitiveIndex();

    params.hit_prim_idx[idx_ray * params.max_prim_slice + num_primitives] = current_prim_idx;

    optixSetPayload_0(num_primitives + 1);
    optixIgnoreIntersection();
}

extern "C" __global__ void __miss__ms_ch()
{
    optixSetPayload_0(__float_as_int(-1.0f));
}


extern "C" __global__ void __closesthit__ch()
{
    float t=optixGetRayTmax();
    optixSetPayload_0(__float_as_int(t));
}
