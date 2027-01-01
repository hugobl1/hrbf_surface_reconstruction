#include <optix.h>

#include "vec_math.h"
#include "helpers.h"
#include "gaussians_aabb.h"
#include "radiance.h"

// #include <curand.h>
// #include <curand_kernel.h>

#define float3_as_ints( u ) float_as_int( u.x ), float_as_int( u.y ), float_as_int( u.z )
#define PI 3.14159265358979323846f
#define ATOMIC_GRAD_COLOR 1u
#define ATOMIC_GRAD_FACTOR_A 2u
#define ATOMIC_GRAD_FACTOR_B 4u
#define ATOMIC_GRAD_RADII 8u
#define ATOMIC_GRAD_POSITION 16u
#define ATOMIC_GRAD_NORMAL 32u
#define ATOMIC_GRAD_GLOBAL_SCALE 64u
#ifdef HERMITE_ZERO_ALPHA_EPS_GRAD_CHECK
#define ALPHA_DENOM_EPSILON 0.0f
#else
#define ALPHA_DENOM_EPSILON 1e-7f
#endif

static __forceinline__ __device__ float gaussianWeight(
    const float squared_distance, const float inverse_two_radius_squared,
    const float radius)
{
#ifdef HARD_SUPPORT_3R
    // Paper, Eq. 19: truncate the Gaussian beyond 3r (tau = 9).
    if (squared_distance > 9.0f * radius * radius) return 0.0f;
#endif
    return expf(-squared_distance * inverse_two_radius_squared) / (2.0f * PI);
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
    float prim_radii=(hit_group_data->radii[primitive_index])*3.0f;
    float inv_radii=1.0f/prim_radii;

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
    const float idx_x = (idx.x+0.5f)/params.image_width;
    const float idx_y = (idx.y+0.5f)/params.image_height;

    const float3 U = params.cam_u;
    const float3 V = params.cam_v;
    const float3 W = params.cam_w;

    const float2 pixel_idx = 2.0f * (make_float2(idx_x, idx_y) - make_float2(params.principal_point_x, params.principal_point_y));
    // const float2 pixel_idx = 2.0f * make_float2(idx_x, idx_y) - 1.0f;

    const float2 cam_tan_half_fov=make_float2(params.cam_tan_half_fovx,params.cam_tan_half_fovy);
    const float2 d = pixel_idx * cam_tan_half_fov;
    origin    = params.cam_eye;
    direction = normalize( d.x * U + d.y * V + W );
}


static __forceinline__ __device__ float vacancy_fn(float implicit_value, float global_scale){
    // Compute the vacancy function
    return 1.0f/(1.0f+expf(-implicit_value*global_scale));
}

static __forceinline__ __device__ void computeBufferForward(const unsigned int idx_ray, const unsigned int p0, const float dt, const float tbuffer,
    const float3 ray_origin, const float3 ray_direction,
    float* buffer){
        for (int prim_iter=0;prim_iter<p0; prim_iter++){
            int primitive_index= params.hit_prim_idx[idx_ray * params.max_prim_slice + prim_iter];
            const float3 gaussian_pos=params.positions[primitive_index];
            const float factor_a=params.factor_a[primitive_index];
            const float factor_b=params.factor_b[primitive_index];
            float3 normal_vec=params.normals[primitive_index];
            float radii=params.radii[primitive_index];
            float inv_radii=1.0f/radii;
            const float inv_two_radii_2=0.5f*inv_radii*inv_radii;

            float3 beta_vec=factor_b*normal_vec;
            const float rho = radianceFactor(factor_a, factor_b);
            float3 prim_color = make_float3(params.color_features[primitive_index*3],params.color_features[primitive_index*3+1],params.color_features[primitive_index*3+2]);

            float3 xhit_xgauss=(ray_origin+ray_direction*(tbuffer))-gaussian_pos;
            for (int index_buffer=0; index_buffer<BUFFER_SIZE+1; index_buffer++){
                const float x2=dot(xhit_xgauss,xhit_xgauss);
                float gaussian_weight=gaussianWeight(x2, inv_two_radii_2, radii);
                float f_xhit=gaussian_weight*(factor_a+dot(beta_vec,xhit_xgauss)*inv_radii);
                if (gaussian_weight > 0.0f) {
                    buffer[index_buffer*5]+=f_xhit;
                    buffer[index_buffer*5+1]+=prim_color.x*gaussian_weight*rho;
                    buffer[index_buffer*5+2]+=prim_color.y*gaussian_weight*rho;
                    buffer[index_buffer*5+3]+=prim_color.z*gaussian_weight*rho;
                    buffer[index_buffer*5+4]+=gaussian_weight*rho;
                }
                xhit_xgauss+=ray_direction*dt;
            }
        }
}

extern "C" __global__ void __raygen__rg()
{
    const uint3 idx_ray= optixGetLaunchIndex();
    const unsigned int idx_ray_flatten = idx_ray.y * params.image_width + idx_ray.x;

    float3 ray_origin, ray_direction;
    computeRay( idx_ray, ray_origin, ray_direction);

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
        return;
    }
    tenter=__int_as_float(p0);

    if(tenter<texit){
        float tbuffer=tenter;
        float t_min_slab;
        float t_max_slab;
        unsigned int p0=0;

        float transmittance_backward=1.0f;
        float3 ray_color_backward = params.ray_colors[idx_ray_flatten];
        const bool use_entropy_grad = params.use_entropy_grad != 0;
        const bool use_transmittance_grad = params.use_transmittance_grad != 0;
        float entropy_pg1_prefix=0.0f;
        float entropy_pg1_total=0.0f;
        float dloss_dentropy=0.0f;
        if (use_entropy_grad) {
            entropy_pg1_total=params.ray_entropy_pg1[idx_ray_flatten];
            dloss_dentropy=params.dloss_dray_entropy[idx_ray_flatten];
        }
        float final_transmittance=0.0f;
        float dloss_dtransmittance=0.0f;
        if (use_transmittance_grad) {
            final_transmittance=params.ray_transmittance[idx_ray_flatten];
            dloss_dtransmittance=params.dloss_dray_transmittance[idx_ray_flatten];
        }

        float3 diff_color=params.dloss_dray_colors[idx_ray_flatten];
        // float3 dcolor_dglobal_scale=make_float3(0.0f);
        float dloss_dglobal_scale=0.0f;
        const float global_scale=params.global_scale;

        if (!use_entropy_grad && !use_transmittance_grad) {
        while(tbuffer<texit
#ifndef HERMITE_NO_EARLY_TERMINATION_GRAD_CHECK
              && transmittance_backward>TRANSMITTANCE_EPSILON
#endif
        ){
#ifdef HERMITE_FIXED_STEP_GRAD_CHECK
        dt=DT;
#else
        float dt_dist=fmaxf(tbuffer/1024.0f,DT);
        float coeff_transmittance=pow(transmittance_backward,-0.33f);
        dt=fminf(dt_dist*coeff_transmittance,4.0f*DT);
#endif
        slab_spacing=dt*BUFFER_SIZE;

        p0=0;

        t_min_slab = tbuffer;
        t_max_slab = tbuffer + slab_spacing;
        if(t_max_slab>tenter)
        {

        optixTrace(
                params.handle,
                ray_origin,
                ray_direction,
                t_min_slab,
                t_max_slab,
                0.0f,
                OptixVisibilityMask( 1 ),
                OPTIX_RAY_FLAG_NONE,
                1,
                2,
                1,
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
                0.0f,
                OptixVisibilityMask( 1 ),
                OPTIX_RAY_FLAG_NONE,
                0,
                2,
                0,
                next_tbuffer
                );
            if (__int_as_float(next_tbuffer)==-1.0f){
                break;
            }
            tbuffer=__int_as_float(next_tbuffer);
            continue;
        }

        float buffer[(BUFFER_SIZE+1)*5]={0.0f};
        computeBufferForward( idx_ray_flatten, p0,dt, tbuffer,
            ray_origin,ray_direction,buffer);

        for(int prim_iter=0;prim_iter<p0; prim_iter++){
            float transmittance_aux = transmittance_backward;
            float3 ray_color_backward_aux = ray_color_backward;

            float dloss_dfactor_a=0.0f;
            float dloss_dfactor_b=0.0f;
            float grad_color = 0.0f;
            float dloss_dradii=0.0f;
            float3 dloss_dpos=make_float3(0.0f);
            float3 dloss_dnormal=make_float3(0.0f);

            int primitive_index= params.hit_prim_idx[idx_ray_flatten * params.max_prim_slice + prim_iter];
            const float3 gaussian_pos=params.positions[primitive_index];
            float radii=params.radii[primitive_index];
            float inv_radii=1.0f/radii;
            float inv_radii_2=inv_radii*inv_radii;
            float inv_radii_3=inv_radii_2*inv_radii;
            float inv_two_radii_2=0.5f*inv_radii_2;
            float3 normal=params.normals[primitive_index];

            float3 prim_color = make_float3(params.color_features[primitive_index*3],params.color_features[primitive_index*3+1],params.color_features[primitive_index*3+2]);
            float factor_a=params.factor_a[primitive_index];
            float factor_b=params.factor_b[primitive_index];

            float3 beta_vec=factor_b*normal;
            const float rho = radianceFactor(factor_a, factor_b);

            float3 xhit_xgauss=(ray_origin+ray_direction*(tbuffer))-gaussian_pos;
            for (int index_buffer=0; index_buffer<(BUFFER_SIZE);index_buffer++){
                float3 color_curr=make_float3(buffer[index_buffer*5+1],buffer[index_buffer*5+2],buffer[index_buffer*5+3]);
                float f_curr=buffer[index_buffer*5+0];
                float w_curr=buffer[index_buffer*5+4];
                bool valid_color_curr = w_curr > 0.0f;
                if(valid_color_curr){
                    color_curr/=w_curr;
                }
                float v_curr=vacancy_fn(0.5f+f_curr, global_scale);
                float3 color_next=make_float3(buffer[(index_buffer+1)*5+1],buffer[(index_buffer+1)*5+2],buffer[(index_buffer+1)*5+3]);
                float f_next=buffer[(index_buffer+1)*5+0];
                float w_next=buffer[(index_buffer+1)*5+4];
                bool valid_color_next = w_next > 0.0f;
                if(valid_color_next){
                    color_next/=w_next;
                }
                if ((!valid_color_curr)&&(!valid_color_next)){
                    xhit_xgauss+=ray_direction*dt;
                    continue;
                }
                float v_next=vacancy_fn(0.5f+f_next, global_scale);

                float color_norm = (valid_color_curr ? 1.0f : 0.0f) + (valid_color_next ? 1.0f : 0.0f);
                float color_coeff_curr = valid_color_curr ? (1.0f / color_norm) : 0.0f;
                float color_coeff_next = valid_color_next ? (1.0f / color_norm) : 0.0f;
                float3 true_color=color_coeff_curr*color_curr + color_coeff_next*color_next;
                float alpha_curr=1.0f - (min(v_curr,v_next)/(max(v_curr,v_next)+ALPHA_DENOM_EPSILON));

                float sign_delta_v= (v_curr-v_next>0.0f)?1.0f:-1.0f;
                float3 dc_dvaux=(transmittance_aux*true_color-ray_color_backward_aux)*sign_delta_v;
                float dL_daux=dot(diff_color,dc_dvaux);

                float x2=dot(xhit_xgauss,xhit_xgauss);
                float dot_x_beta=dot(xhit_xgauss,beta_vec);
                float gaussian_weight=gaussianWeight(x2, inv_two_radii_2, radii);

                if(prim_iter==0){
                    dloss_dglobal_scale+=dL_daux*(1.0f-v_curr)*(0.5f+f_curr);
                }
                dloss_dfactor_a+=dL_daux*(1.0f-v_curr)*global_scale*gaussian_weight;

                float3 dimplicit_dpos=gaussian_weight*(factor_a*xhit_xgauss*inv_radii_2
                    +inv_radii_3*dot_x_beta*xhit_xgauss
                    -inv_radii*beta_vec);
                dloss_dpos+=dL_daux*(1.0f-v_curr)*global_scale*dimplicit_dpos;

                float3 dloss_dbeta_vec_aux=dL_daux*(1.0f-v_curr)*global_scale*(gaussian_weight*xhit_xgauss*inv_radii);
                dloss_dnormal+=dloss_dbeta_vec_aux*factor_b;
                dloss_dfactor_b+=dot(dloss_dbeta_vec_aux,normal);

                float dimplicit_dradius=gaussian_weight*(
                    factor_a*x2*inv_radii_3
                    +inv_radii_2*inv_radii_2*dot_x_beta*x2
                    -inv_radii_2*dot_x_beta);
                dloss_dradii+=dL_daux*(1.0f-v_curr)*global_scale*dimplicit_dradius;

                if(valid_color_curr){
                    float dloss_drho=dot(color_coeff_curr*alpha_curr*transmittance_aux*(prim_color-color_curr)*(gaussian_weight/w_curr), diff_color);
                    accumulateRadianceGradient(factor_a, factor_b, dloss_drho, dloss_dfactor_a, dloss_dfactor_b);

                    grad_color+=color_coeff_curr*(alpha_curr*transmittance_aux*gaussian_weight*rho)/w_curr;
                    dloss_dpos+=color_coeff_curr*dot(diff_color,(alpha_curr*transmittance_aux*rho*(prim_color-color_curr)/w_curr))*(gaussian_weight*xhit_xgauss*inv_radii_2);
                    dloss_dradii+=dot(diff_color,color_coeff_curr*alpha_curr*transmittance_aux*rho*((prim_color-color_curr)/w_curr)*(gaussian_weight*inv_radii_3*x2));
                }

                xhit_xgauss+=ray_direction*dt;

                x2=dot(xhit_xgauss,xhit_xgauss);
                dot_x_beta=dot(xhit_xgauss,beta_vec);
                gaussian_weight=gaussianWeight(x2, inv_two_radii_2, radii);

                if(prim_iter==0){
                    dloss_dglobal_scale-=dL_daux*(1.0f-v_next)*(0.5f+f_next);
                }
                dloss_dfactor_a+=-dL_daux*(1.0f-v_next)*global_scale*gaussian_weight;

                dimplicit_dpos=gaussian_weight*(factor_a*xhit_xgauss*inv_radii_2
                    +inv_radii_3*dot_x_beta*xhit_xgauss
                    -inv_radii*beta_vec);
                dloss_dpos+=-dL_daux*(1.0f-v_next)*global_scale*dimplicit_dpos;

                dloss_dbeta_vec_aux=-dL_daux*(1.0f-v_next)*global_scale*(gaussian_weight*xhit_xgauss*inv_radii);
                dloss_dnormal+=dloss_dbeta_vec_aux*factor_b;
                dloss_dfactor_b+=dot(dloss_dbeta_vec_aux,normal);

                dimplicit_dradius=gaussian_weight*(
                    factor_a*x2*inv_radii_3
                    +inv_radii_2*inv_radii_2*dot_x_beta*x2
                    -inv_radii_2*dot_x_beta);
                dloss_dradii+=-dL_daux*(1.0f-v_next)*global_scale*dimplicit_dradius;

                if(valid_color_next){
                    grad_color+=color_coeff_next*(alpha_curr*transmittance_aux*rho*gaussian_weight)/w_next;
                    float dloss_drho=dot(diff_color,color_coeff_next*alpha_curr*transmittance_aux*(prim_color-color_next)*(gaussian_weight/w_next));
                    accumulateRadianceGradient(factor_a, factor_b, dloss_drho, dloss_dfactor_a, dloss_dfactor_b);
                    dloss_dpos+=color_coeff_next*dot(diff_color,(alpha_curr*transmittance_aux*rho*(prim_color-color_next)/w_next))*(gaussian_weight*xhit_xgauss*inv_radii_2);
                    dloss_dradii+=dot(diff_color,color_coeff_next*alpha_curr*transmittance_aux*rho*((prim_color-color_next)/w_next)*(gaussian_weight*inv_radii_3*x2));
                }
                ray_color_backward_aux-=transmittance_aux*alpha_curr*true_color;
                transmittance_aux*=1.0f-alpha_curr;
            }

            const unsigned int atomic_grad_mask = params.atomic_grad_mask;
            if (atomic_grad_mask == (ATOMIC_GRAD_COLOR | ATOMIC_GRAD_FACTOR_A | ATOMIC_GRAD_FACTOR_B |
                                     ATOMIC_GRAD_RADII | ATOMIC_GRAD_POSITION | ATOMIC_GRAD_NORMAL |
                                     ATOMIC_GRAD_GLOBAL_SCALE)) {
                atomicAdd(&(params.color_features_grad[primitive_index].x),diff_color.x*grad_color);
                atomicAdd(&(params.color_features_grad[primitive_index].y),diff_color.y*grad_color);
                atomicAdd(&(params.color_features_grad[primitive_index].z),diff_color.z*grad_color);
                atomicAdd(&(params.factor_a_grad[primitive_index]),dloss_dfactor_a);
                atomicAdd(&(params.factor_b_grad[primitive_index]),dloss_dfactor_b);
                atomicAdd(&(params.radii_grad[primitive_index]),dloss_dradii);
                atomicAdd(&(params.positions_grad[primitive_index].x),dloss_dpos.x);
                atomicAdd(&(params.positions_grad[primitive_index].y),dloss_dpos.y);
                atomicAdd(&(params.positions_grad[primitive_index].z),dloss_dpos.z);
                atomicAdd(&(params.normals_grad[primitive_index].x),dloss_dnormal.x);
                atomicAdd(&(params.normals_grad[primitive_index].y),dloss_dnormal.y);
                atomicAdd(&(params.normals_grad[primitive_index].z),dloss_dnormal.z);
            } else {
            if (atomic_grad_mask & ATOMIC_GRAD_COLOR) {
                atomicAdd(&(params.color_features_grad[primitive_index].x),diff_color.x*grad_color);
                atomicAdd(&(params.color_features_grad[primitive_index].y),diff_color.y*grad_color);
                atomicAdd(&(params.color_features_grad[primitive_index].z),diff_color.z*grad_color);
            }
            if (atomic_grad_mask & ATOMIC_GRAD_FACTOR_A) {
                atomicAdd(&(params.factor_a_grad[primitive_index]),dloss_dfactor_a);
            }
            if (atomic_grad_mask & ATOMIC_GRAD_FACTOR_B) {
                atomicAdd(&(params.factor_b_grad[primitive_index]),dloss_dfactor_b);
            }
            if (atomic_grad_mask & ATOMIC_GRAD_RADII) {
                atomicAdd(&(params.radii_grad[primitive_index]),dloss_dradii);
            }
            if (atomic_grad_mask & ATOMIC_GRAD_POSITION) {
                atomicAdd(&(params.positions_grad[primitive_index].x),dloss_dpos.x);
                atomicAdd(&(params.positions_grad[primitive_index].y),dloss_dpos.y);
                atomicAdd(&(params.positions_grad[primitive_index].z),dloss_dpos.z);
            }
            if (atomic_grad_mask & ATOMIC_GRAD_NORMAL) {
                atomicAdd(&(params.normals_grad[primitive_index].x),dloss_dnormal.x);
                atomicAdd(&(params.normals_grad[primitive_index].y),dloss_dnormal.y);
                atomicAdd(&(params.normals_grad[primitive_index].z),dloss_dnormal.z);
            }
            }

            if(prim_iter==p0-1){
                ray_color_backward = ray_color_backward_aux;
                transmittance_backward = transmittance_aux;
            }
        }
        }
        tbuffer+=slab_spacing;
        }
        if (params.atomic_grad_mask & ATOMIC_GRAD_GLOBAL_SCALE) {
            atomicAdd(&(params.global_scale_grad[0]),dloss_dglobal_scale);
        }
        return;
        }

        while(tbuffer<texit
#ifndef HERMITE_NO_EARLY_TERMINATION_GRAD_CHECK
              && transmittance_backward>TRANSMITTANCE_EPSILON
#endif
        ){
        // Mixte des 2
#ifdef HERMITE_FIXED_STEP_GRAD_CHECK
        dt=DT;
#else
        float dt_dist=fmaxf(tbuffer/1024.0f,DT);
        float coeff_transmittance=pow(transmittance_backward,-0.33f);
        dt=fminf(dt_dist*coeff_transmittance,4.0f*DT);
#endif
        slab_spacing=dt*BUFFER_SIZE;

        p0=0;

        t_min_slab = tbuffer;
        t_max_slab = tbuffer + slab_spacing;
        if(t_max_slab>tenter)
        {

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

        float buffer[(BUFFER_SIZE+1)*5]={0.0f};
        computeBufferForward( idx_ray_flatten, p0,dt, tbuffer,
            ray_origin,ray_direction,buffer);

        for(int prim_iter=0;prim_iter<p0; prim_iter++){
            float transmittance_aux = transmittance_backward;
            float3 ray_color_backward_aux = ray_color_backward;
            float entropy_pg1_prefix_aux = entropy_pg1_prefix;

            float dloss_dfactor_a=0.0f;
            float dloss_dfactor_b=0.0f;
            float grad_color = 0.0f;
            float dloss_dradii=0.0f;
            float3 dloss_dpos=make_float3(0.0f);
            float3 dloss_dnormal=make_float3(0.0f);

            int primitive_index= params.hit_prim_idx[idx_ray_flatten * params.max_prim_slice + prim_iter];
            const float3 gaussian_pos=params.positions[primitive_index];
            float radii=params.radii[primitive_index];
            float inv_radii=1.0f/radii;
            float inv_radii_2=inv_radii*inv_radii;
            float inv_radii_3=inv_radii_2*inv_radii;
            float inv_two_radii_2=0.5f*inv_radii_2;
            float3 normal=params.normals[primitive_index];

            float3 prim_color = make_float3(params.color_features[primitive_index*3],params.color_features[primitive_index*3+1],params.color_features[primitive_index*3+2]);
            float factor_a=params.factor_a[primitive_index];
            float factor_b=params.factor_b[primitive_index];

            float3 beta_vec=factor_b*normal;
            const float rho = radianceFactor(factor_a, factor_b);

            float3 xhit_xgauss=(ray_origin+ray_direction*(tbuffer))-gaussian_pos;
            for (int index_buffer=0; index_buffer<(BUFFER_SIZE);index_buffer++){
                float3 color_curr=make_float3(buffer[index_buffer*5+1],buffer[index_buffer*5+2],buffer[index_buffer*5+3]);
                float f_curr=buffer[index_buffer*5+0];
                float w_curr=buffer[index_buffer*5+4];
                bool valid_color_curr = w_curr > 0.0f;
                if(valid_color_curr){
                    color_curr/=w_curr;
                }
                float v_curr=vacancy_fn(0.5f+f_curr, global_scale);
                float3 color_next=make_float3(buffer[(index_buffer+1)*5+1],buffer[(index_buffer+1)*5+2],buffer[(index_buffer+1)*5+3]);
                float f_next=buffer[(index_buffer+1)*5+0];
                float w_next=buffer[(index_buffer+1)*5+4];
                bool valid_color_next = w_next > 0.0f;
                if(valid_color_next){
                    color_next/=w_next;
                }
                if ((!valid_color_curr)&&(!valid_color_next)){
                    xhit_xgauss+=ray_direction*dt;
                    continue;
                }
                float v_next=vacancy_fn(0.5f+f_next, global_scale);

                float color_norm = (valid_color_curr ? 1.0f : 0.0f) + (valid_color_next ? 1.0f : 0.0f);
                float color_coeff_curr = valid_color_curr ? (1.0f / color_norm) : 0.0f;
                float color_coeff_next = valid_color_next ? (1.0f / color_norm) : 0.0f;
                float3 true_color=color_coeff_curr*color_curr + color_coeff_next*color_next;
                float alpha_curr=1.0f - (min(v_curr,v_next)/(max(v_curr,v_next)+ALPHA_DENOM_EPSILON));
                float entropy_pg1_curr=0.0f;
                float dloss_dalpha_entropy=0.0f;
                if (use_entropy_grad) {
                    float p_entropy=transmittance_aux*alpha_curr;
                    float log_p=logf(fmaxf(p_entropy, 1e-12f));
                    if (p_entropy > 1e-12f) {
                        entropy_pg1_curr=p_entropy*(log_p+1.0f);
                    }
                    float entropy_pg1_suffix=entropy_pg1_total - entropy_pg1_prefix_aux - entropy_pg1_curr;
                    dloss_dalpha_entropy=dloss_dentropy*(
                        -transmittance_aux*(log_p+1.0f)
                        + entropy_pg1_suffix/(fmaxf(1.0f-alpha_curr, 1e-6f))
                    );
                }

                float sign_delta_v= (v_curr-v_next>0.0f)?1.0f:-1.0f;
                float3 dc_dvaux=(transmittance_aux*true_color-ray_color_backward_aux)*sign_delta_v;
                float dL_daux=dot(diff_color,dc_dvaux);
                dL_daux+=dloss_dalpha_entropy*(1.0f-alpha_curr)*sign_delta_v;
                if (use_transmittance_grad) {
                    dL_daux-=dloss_dtransmittance*final_transmittance*sign_delta_v;
                }

                // Calcul de fj(x_i) et wj(x_i)
                float x2=dot(xhit_xgauss,xhit_xgauss);
                float dot_x_beta=dot(xhit_xgauss,beta_vec);
                float gaussian_weight=gaussianWeight(x2, inv_two_radii_2, radii);

                if(prim_iter==0){
                    dloss_dglobal_scale+=dL_daux*(1.0f-v_curr)*(0.5f+f_curr);
                }
                dloss_dfactor_a+=dL_daux*(1.0f-v_curr)*global_scale*gaussian_weight;

                float3 dimplicit_dpos=gaussian_weight*(factor_a*xhit_xgauss*inv_radii_2
                    +inv_radii_3*dot_x_beta*xhit_xgauss
                    -inv_radii*beta_vec);
                dloss_dpos+=dL_daux*(1.0f-v_curr)*global_scale*dimplicit_dpos;

                float3 dloss_dbeta_vec_aux=dL_daux*(1.0f-v_curr)*global_scale*(gaussian_weight*xhit_xgauss*inv_radii);
                dloss_dnormal+=dloss_dbeta_vec_aux*factor_b;
                dloss_dfactor_b+=dot(dloss_dbeta_vec_aux,normal);

                float dimplicit_dradius=gaussian_weight*(
                    factor_a*x2*inv_radii_3
                    +inv_radii_2*inv_radii_2*dot_x_beta*x2
                    -inv_radii_2*dot_x_beta);
                dloss_dradii+=dL_daux*(1.0f-v_curr)*global_scale*dimplicit_dradius;

                if(valid_color_curr){
                    //Dev 1
                    float dloss_drho=dot(color_coeff_curr*alpha_curr*transmittance_aux*(prim_color-color_curr)*(gaussian_weight/w_curr), diff_color);
                    accumulateRadianceGradient(factor_a, factor_b, dloss_drho, dloss_dfactor_a, dloss_dfactor_b);
                    // dloss_dfactor_b+=dot(0.5f*alpha_curr*transmittance_aux*(prim_color-color_curr)*(gaussian_weight/w_curr), diff_color);
                    // dcolor_dconfidence+=

                    // Grad_color
                    //Dev 1
                    grad_color+=color_coeff_curr*(alpha_curr*transmittance_aux*gaussian_weight*rho)/w_curr;
                    //Derivative position
                    //Color part
                    //Dev 3
                    dloss_dpos+=color_coeff_curr*dot(diff_color,(alpha_curr*transmittance_aux*rho*(prim_color-color_curr)/w_curr))*(gaussian_weight*xhit_xgauss*inv_radii_2);
                    //Dev 3
                    dloss_dradii+=dot(diff_color,color_coeff_curr*alpha_curr*transmittance_aux*rho*((prim_color-color_curr)/w_curr)*(gaussian_weight*inv_radii_3*x2));
                }

                xhit_xgauss+=ray_direction*dt;

                x2=dot(xhit_xgauss,xhit_xgauss);
                dot_x_beta=dot(xhit_xgauss,beta_vec);
                gaussian_weight=gaussianWeight(x2, inv_two_radii_2, radii);

                if(prim_iter==0){
                    dloss_dglobal_scale-=dL_daux*(1.0f-v_next)*(0.5f+f_next);
                }
                dloss_dfactor_a+=-dL_daux*(1.0f-v_next)*global_scale*gaussian_weight;

                dimplicit_dpos=gaussian_weight*(factor_a*xhit_xgauss*inv_radii_2
                    +inv_radii_3*dot_x_beta*xhit_xgauss
                    -inv_radii*beta_vec);
                dloss_dpos+=-dL_daux*(1.0f-v_next)*global_scale*dimplicit_dpos;

                dloss_dbeta_vec_aux=-dL_daux*(1.0f-v_next)*global_scale*(gaussian_weight*xhit_xgauss*inv_radii);
                dloss_dnormal+=dloss_dbeta_vec_aux*factor_b;
                dloss_dfactor_b+=dot(dloss_dbeta_vec_aux,normal);

                dimplicit_dradius=gaussian_weight*(
                    factor_a*x2*inv_radii_3
                    +inv_radii_2*inv_radii_2*dot_x_beta*x2
                    -inv_radii_2*dot_x_beta);
                dloss_dradii+=-dL_daux*(1.0f-v_next)*global_scale*dimplicit_dradius;

                if(valid_color_next){
                    // Grad_color
                    //Dev 2
                    grad_color+=color_coeff_next*(alpha_curr*transmittance_aux*rho*gaussian_weight)/w_next;
                    //Derivative position
                    // dcolor_dconfidence+=0.5f*alpha_curr*transmittance_aux*(prim_color-color_next)*(gaussian_weight/w_next);
                    // dloss_dfactor_b+=dot(diff_color,0.5f*alpha_curr*transmittance_aux*(prim_color-color_next)*(gaussian_weight/w_next));
                    float dloss_drho=dot(diff_color,color_coeff_next*alpha_curr*transmittance_aux*(prim_color-color_next)*(gaussian_weight/w_next));
                    accumulateRadianceGradient(factor_a, factor_b, dloss_drho, dloss_dfactor_a, dloss_dfactor_b);
                    //Color part
                    //Dev 4
                    dloss_dpos+=color_coeff_next*dot(diff_color,(alpha_curr*transmittance_aux*rho*(prim_color-color_next)/w_next))*(gaussian_weight*xhit_xgauss*inv_radii_2);
                    //Dev 4
                    dloss_dradii+=dot(diff_color,color_coeff_next*alpha_curr*transmittance_aux*rho*((prim_color-color_next)/w_next)*(gaussian_weight*inv_radii_3*x2));
                }
                ray_color_backward_aux-=transmittance_aux*alpha_curr*true_color;
                transmittance_aux*=1.0f-alpha_curr;
                entropy_pg1_prefix_aux+=entropy_pg1_curr;
            }
            // //Check if dcolor_dfactor_a is nan
            // if (isnan(dcolor_dfactor_a.x) || isnan(dcolor_dfactor_a.y) || isnan(dcolor_dfactor_a.z)){
            //     printf("dcolor_dfactor_a is nan\n");
            // }

            const unsigned int atomic_grad_mask = params.atomic_grad_mask;
            if (atomic_grad_mask == (ATOMIC_GRAD_COLOR | ATOMIC_GRAD_FACTOR_A | ATOMIC_GRAD_FACTOR_B |
                                     ATOMIC_GRAD_RADII | ATOMIC_GRAD_POSITION | ATOMIC_GRAD_NORMAL |
                                     ATOMIC_GRAD_GLOBAL_SCALE)) {
                atomicAdd(&(params.color_features_grad[primitive_index].x),diff_color.x*grad_color);
                atomicAdd(&(params.color_features_grad[primitive_index].y),diff_color.y*grad_color);
                atomicAdd(&(params.color_features_grad[primitive_index].z),diff_color.z*grad_color);
                atomicAdd(&(params.factor_a_grad[primitive_index]),dloss_dfactor_a);
                atomicAdd(&(params.factor_b_grad[primitive_index]),dloss_dfactor_b);
                atomicAdd(&(params.radii_grad[primitive_index]),dloss_dradii);
                atomicAdd(&(params.positions_grad[primitive_index].x),dloss_dpos.x);
                atomicAdd(&(params.positions_grad[primitive_index].y),dloss_dpos.y);
                atomicAdd(&(params.positions_grad[primitive_index].z),dloss_dpos.z);
                atomicAdd(&(params.normals_grad[primitive_index].x),dloss_dnormal.x);
                atomicAdd(&(params.normals_grad[primitive_index].y),dloss_dnormal.y);
                atomicAdd(&(params.normals_grad[primitive_index].z),dloss_dnormal.z);
            } else {
            if (atomic_grad_mask & ATOMIC_GRAD_COLOR) {
                atomicAdd(&(params.color_features_grad[primitive_index].x),diff_color.x*grad_color);
                atomicAdd(&(params.color_features_grad[primitive_index].y),diff_color.y*grad_color);
                atomicAdd(&(params.color_features_grad[primitive_index].z),diff_color.z*grad_color);
            }
            if (atomic_grad_mask & ATOMIC_GRAD_FACTOR_A) {
                atomicAdd(&(params.factor_a_grad[primitive_index]),dloss_dfactor_a);
            }
            if (atomic_grad_mask & ATOMIC_GRAD_FACTOR_B) {
                atomicAdd(&(params.factor_b_grad[primitive_index]),dloss_dfactor_b);
            }
            if (atomic_grad_mask & ATOMIC_GRAD_RADII) {
                atomicAdd(&(params.radii_grad[primitive_index]),dloss_dradii);
            }
            if (atomic_grad_mask & ATOMIC_GRAD_POSITION) {
                atomicAdd(&(params.positions_grad[primitive_index].x),dloss_dpos.x);
                atomicAdd(&(params.positions_grad[primitive_index].y),dloss_dpos.y);
                atomicAdd(&(params.positions_grad[primitive_index].z),dloss_dpos.z);
            }
            if (atomic_grad_mask & ATOMIC_GRAD_NORMAL) {
                atomicAdd(&(params.normals_grad[primitive_index].x),dloss_dnormal.x);
                atomicAdd(&(params.normals_grad[primitive_index].y),dloss_dnormal.y);
                atomicAdd(&(params.normals_grad[primitive_index].z),dloss_dnormal.z);
            }
            }

            if(prim_iter==p0-1){
                ray_color_backward = ray_color_backward_aux;
                transmittance_backward = transmittance_aux;
                entropy_pg1_prefix = entropy_pg1_prefix_aux;
            }
        }
        }
        tbuffer+=slab_spacing;
    }
    // atomicAdd(&(params.global_scale_grad[0]),diff_color.x*dcolor_dglobal_scale.x+
    //     diff_color.y*dcolor_dglobal_scale.y+
    //     diff_color.z*dcolor_dglobal_scale.z);
    if (params.atomic_grad_mask & ATOMIC_GRAD_GLOBAL_SCALE) {
        atomicAdd(&(params.global_scale_grad[0]),dloss_dglobal_scale);
    }
    }
}


extern "C" __global__ void __miss__ms_ah()
{

}

extern "C" __global__ void __anyhit__ah() {
    const unsigned int num_primitives = optixGetPayload_0();

    if (num_primitives >= params.max_prim_slice) {
        optixTerminateRay();
        return;
    }


    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim= optixGetLaunchDimensions();
    const unsigned int idx_ray= idx.x + idx.y * dim.x;
    // const unsigned int idx_ray= idx.x;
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
