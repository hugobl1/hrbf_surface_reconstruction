#include <optix.h>

#include "vec_math.h"
#include "helpers.h"
#include "gaussians_aabb.h"
#include "radiance.h"

#define PI 3.14159265358979323846f

static __forceinline__ __device__ float gaussianWeight(
    const float squared_distance, const float radius)
{
#ifdef HARD_SUPPORT_3R
    if (squared_distance > 9.0f * radius * radius) return 0.0f;
#endif
    return expf(-squared_distance / (2.0f * radius * radius)) / (2.0f * PI);
}

extern "C" {
__constant__ Params params;
}

extern "C" __global__ void __intersection__gaussian()
{
    const sphere::SphereHitGroupData* hit_group_data =
        reinterpret_cast<sphere::SphereHitGroupData*>(optixGetSbtDataPointer());

    const unsigned int primitive_index = optixGetPrimitiveIndex();
    const float3 ray_origin = optixGetWorldRayOrigin();
    const float3 ray_direction = optixGetWorldRayDirection();
    const float ray_tmin = optixGetRayTmin();
    const float ray_tmax = optixGetRayTmax();

    const float3 center = hit_group_data->positions[primitive_index];
    const float support_scale = fminf(fmaxf(params.support_point_scale, 0.001f), 3.0f);
    const float radius = hit_group_data->radii[primitive_index] *
                         (params.surface_shading == 3u ? support_scale : 3.0f);
    const float inv_radius = 1.0f / radius;

    const float3 O = ray_origin - center;
    const float3 O_scaled = O * inv_radius;
    const float3 D_scaled_raw = ray_direction * inv_radius;
    const float l = 1.0f / length(D_scaled_raw);
    const float3 D_scaled = D_scaled_raw * l;

    const float b = -dot(O_scaled, D_scaled);
    const float c = dot(O_scaled, O_scaled) - 1.0f;
    const float dist2 = dot(O_scaled + b * D_scaled, O_scaled + b * D_scaled);
    const float disc = 1.0f - dist2;

    if (disc > 1e-7f) {
        const float sdisc = sqrtf(disc);
        const int sign_b = (b > 0.0f) ? 1 : -1;
        const float q = b + sign_b * sdisc;
        const float root1 = (c / q) * l;
        const float root2 = q * l;

        const float near_t = fminf(root1, root2);
        const float far_t = fmaxf(root1, root2);
        const float min_t = fmaxf(ray_tmin, near_t);
        const float max_t = fminf(ray_tmax, far_t);
        if (min_t <= max_t) {
            optixReportIntersection(min_t, 0);
        }
    }
}

static __forceinline__ __device__ void computeRay(const uint3 idx, const uint3 dim, float3& origin, float3& direction)
{
    const float3 eye = params.eye;
    const float3 U = params.U;
    const float3 V = params.V;
    const float3 W = params.W;
    const float idx_x = (idx.x + 0.5f) / static_cast<float>(dim.x);
    const float idx_y = (idx.y + 0.5f) / static_cast<float>(dim.y);
    const float2 pixel_idx = 2.0f * make_float2(idx_x, idx_y) - 1.0f;

    origin = eye;
    direction = normalize(pixel_idx.x * U + pixel_idx.y * V + W);
}

static __forceinline__ __device__ void computeBufferForward(
    const unsigned int idx_ray,
    const unsigned int p0,
    const float tbuffer,
    const float3 ray_origin,
    const float3 ray_direction,
    const float dt,
    float* buffer)
{
    for (int prim_iter = 0; prim_iter < p0; prim_iter++) {
        const int primitive_index = params.hit_sphere_idx[idx_ray * params.max_prim_slice + prim_iter];

        const float3 pos = params.positions[primitive_index];
        const float factor_a = params.factor_a[primitive_index];
        const float factor_b = params.factor_b[primitive_index];
        const float radius = params.radii[primitive_index];
        const float inv_radius = 1.0f / radius;
        const float3 normal = params.normals[primitive_index];
        const float3 beta_vec = factor_b * normal;
        const float rho = radianceFactor(factor_a, factor_b);

        const float3 color = make_float3(
            params.color_features[primitive_index * 3 + 0],
            params.color_features[primitive_index * 3 + 1],
            params.color_features[primitive_index * 3 + 2]
        );

        float3 x = ray_origin + ray_direction * tbuffer - pos;
        for (int i = 0; i < BUFFER_SIZE + 1; i++) {
            const float gaussian_weight = gaussianWeight(dot(x, x), radius);
            const float f_x = gaussian_weight * (factor_a + dot(beta_vec, x) * inv_radius);

            if (gaussian_weight > 0.0f) {
                buffer[i * 5 + 0] += f_x;
                buffer[i * 5 + 1] += color.x * gaussian_weight * rho;
                buffer[i * 5 + 2] += color.y * gaussian_weight * rho;
                buffer[i * 5 + 3] += color.z * gaussian_weight * rho;
                buffer[i * 5 + 4] += gaussian_weight * rho;
            }
            x += ray_direction * dt;
        }
    }
}

static __forceinline__ __device__ float evalImplicitAtPoint(
    const unsigned int idx_ray,
    const unsigned int primitive_count,
    const float3 x_world)
{
    float f = 0.5f;

    for (unsigned int prim_iter = 0; prim_iter < primitive_count; ++prim_iter) {
        const int primitive_index = params.hit_sphere_idx[idx_ray * params.max_prim_slice + prim_iter];

        const float3 pos = params.positions[primitive_index];
        const float factor_a = params.factor_a[primitive_index];
        const float factor_b = params.factor_b[primitive_index];
        const float radius = params.radii[primitive_index];
        const float inv_radius = 1.0f / radius;
        const float3 beta_vec = factor_b * params.normals[primitive_index];

        const float3 x = x_world - pos;
        const float r2 = radius * radius;
        const float x2 = dot(x, x);
        if (x2 > 9.0f * r2) {
            continue;
        }
        const float w = expf(-x2 / (2.0f * r2)) / (2.0f * PI);
        const float h = factor_a + dot(beta_vec, x) * inv_radius;
        f += w * h;
    }

    return f;
}

static __forceinline__ __device__ float3 implicitSliceColor(const float implicit_value)
{
    const float strength = fminf(1.0f, fabsf(implicit_value) * params.implicit_slice_color_scale);
    const float3 zero_color = make_float3(1.0f);
    const float3 inside_color = make_float3(1.0f, 0.00f, 0.00f);
    const float3 outside_color = make_float3(0.00f, 0.00f, 1.0f);
    const float3 signed_color = implicit_value < 0.0f ? inside_color : outside_color;
    return (1.0f - strength) * zero_color + strength * signed_color;
}

static __forceinline__ __device__ float3 supportPointColor(
    const unsigned int primitive_index,
    const float3 hit_point,
    const float3 ray_direction)
{
    const float3 center = params.positions[primitive_index];
    const float visual_radius = fmaxf(params.radii[primitive_index] * params.support_point_scale, 1e-6f);
    const float3 normal = normalize((hit_point - center) / visual_radius);
    const float diffuse = fmaxf(0.0f, dot(normal, -1.0f * ray_direction));
    const float shade = 0.25f + 0.75f * diffuse;

    float3 base_color = make_float3(0.95f, 0.78f, 0.18f);
    if (params.support_point_color_mode == 0u) {
        base_color = make_float3(
            params.color_features[primitive_index * 3 + 0],
            params.color_features[primitive_index * 3 + 1],
            params.color_features[primitive_index * 3 + 2]
        );
    }
    return shade * base_color;
}

static __forceinline__ __device__ void colorBlending(
    const unsigned int idx_ray,
    const unsigned int p0,
    const float tbuffer,
    const float3 ray_origin,
    const float3 ray_direction,
    const float dt,
    float* buffer,
    float3& ray_color,
    float& transmittance,
    float& depth)
{
    computeBufferForward(idx_ray, p0, tbuffer, ray_origin, ray_direction, dt, buffer);

    for (int i = 0; i < BUFFER_SIZE; i++) {
        const float t_sample = tbuffer + i * dt;
        const float total_weight_prev = buffer[i * 5 + 4];
        const float total_weight_next = buffer[(i + 1) * 5 + 4];
        const bool valid_color_prev = total_weight_prev > 0.0f;
        const bool valid_color_next = total_weight_next > 0.0f;

        if (!valid_color_prev && !valid_color_next) {
            continue;
        }

        const float implicit_prev = 0.5f + buffer[i * 5 + 0];
        const float implicit_next = 0.5f + buffer[(i + 1) * 5 + 0];

        const float vacancy_prev = 1.0f / (1.0f + expf(-params.global_scale * implicit_prev));
        const float vacancy_next = 1.0f / (1.0f + expf(-params.global_scale * implicit_next));
        // if(idx_ray==0){printf("global_scale: %f \n",params.global_scale);}
        const float alpha = 1.0f - fminf(vacancy_prev, vacancy_next) /
                            (fmaxf(vacancy_prev, vacancy_next) + 1e-7f);

        float3 interval_color = make_float3(0.0f);
        float interval_color_weight = 0.0f;
        if (valid_color_prev) {
            interval_color += make_float3(buffer[i * 5 + 1], buffer[i * 5 + 2], buffer[i * 5 + 3]) / total_weight_prev;
            interval_color_weight += 1.0f;
        }
        if (valid_color_next) {
            interval_color += make_float3(buffer[(i + 1) * 5 + 1], buffer[(i + 1) * 5 + 2], buffer[(i + 1) * 5 + 3]) / total_weight_next;
            interval_color_weight += 1.0f;
        }

        ray_color += transmittance * alpha * (interval_color / interval_color_weight);
        depth += transmittance * alpha * t_sample;
        transmittance *= 1.0f - alpha;
    }
}

extern "C" __global__ void __raygen__rg()
{
    const uint3 idx_ray = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    const unsigned int idx_ray_flatten = idx_ray.y * params.width + idx_ray.x;

    float3 ray_origin, ray_direction;
    computeRay(idx_ray, dim, ray_origin, ray_direction);

    const float3 bbox_min = params.bbox_min;
    const float3 bbox_max = params.bbox_max;
    const float3 t0 = (bbox_min - ray_origin) / ray_direction;
    const float3 t1 = (bbox_max - ray_origin) / ray_direction;
    const float3 tmin = fminf(t0, t1);
    const float3 tmax = fmaxf(t0, t1);
    float tenter = fmaxf(0.0f, fmaxf(tmin.x, fmaxf(tmin.y, tmin.z)));
    const float texit = fminf(tmax.x, fminf(tmax.y, tmax.z));

    if (params.surface_shading == 3u) {
        unsigned int hit_t = 0;
        unsigned int hit_prim = 0xffffffffu;
        optixTrace(
            params.trav_handle,
            ray_origin,
            ray_direction,
            tenter,
            texit,
            0.0f,
            OptixVisibilityMask(1),
            OPTIX_RAY_FLAG_NONE,
            0,
            2,
            0,
            hit_t,
            hit_prim
        );

        float3 ray_color = make_float3(1.0f);
        float ray_depth = 0.0f;
        if (__int_as_float(hit_t) != -1.0f && hit_prim != 0xffffffffu) {
            ray_depth = __int_as_float(hit_t);
            const float3 hit_point = ray_origin + ray_direction * ray_depth;
            ray_color = supportPointColor(hit_prim, hit_point, ray_direction);
        }

        params.frame_buffer[idx_ray.y * params.width + idx_ray.x] = make_color(ray_color);
        params.depth_buffer[idx_ray.y * params.width + idx_ray.x] = ray_depth;
        if (params.transmittance_buffer) {
            params.transmittance_buffer[idx_ray.y * params.width + idx_ray.x] =
                (__int_as_float(hit_t) == -1.0f) ? 1.0f : 0.0f;
        }
        return;
    }

    const bool render_implicit_slice = params.surface_shading == 2u;
    bool has_slice_color = false;
    float3 slice_color = implicitSliceColor(0.5f);
    float slice_depth = 0.0f;

    if (render_implicit_slice) {
        const float3 plane_normal = normalize(params.W);
        const float3 plane_center = 0.5f * (bbox_min + bbox_max) + plane_normal * params.implicit_slice_offset;
        const float denom = dot(ray_direction, plane_normal);

        if (fabsf(denom) > 1e-6f) {
            const float t_plane = dot(plane_center - ray_origin, plane_normal) / denom;
            slice_depth = t_plane;

            if (t_plane >= tenter && t_plane <= texit) {
                unsigned int slice_count = 0;
                optixTrace(
                    params.trav_handle,
                    ray_origin,
                    ray_direction,
                    fmaxf(tenter, t_plane - DT),
                    fminf(texit, t_plane + DT),
                    0.0f,
                    OptixVisibilityMask(1),
                    OPTIX_RAY_FLAG_NONE,
                    1,
                    2,
                    1,
                    slice_count
                );

                const float3 x_plane = ray_origin + ray_direction * t_plane;
                const float implicit_value = evalImplicitAtPoint(idx_ray_flatten, slice_count, x_plane);
                slice_color = implicitSliceColor(implicit_value);
                has_slice_color = true;
            }
        }

        if (params.implicit_slice_overlay == 0u) {
            params.frame_buffer[idx_ray.y * params.width + idx_ray.x] = make_color(slice_color);
            params.depth_buffer[idx_ray.y * params.width + idx_ray.x] = slice_depth;
            if (params.transmittance_buffer) {
                params.transmittance_buffer[idx_ray.y * params.width + idx_ray.x] = 1.0f;
            }
            return;
        }
    }

    float dt = DT;
    float slab_spacing = dt * BUFFER_SIZE;
    float transmittance = 1.0f;
    float3 ray_color = make_float3(0.0f);
    float ray_depth = 0.0f;

    unsigned int p0;
    optixTrace(
        params.trav_handle,
        ray_origin,
        ray_direction,
        tenter,
        texit,
        0.0f,
        OptixVisibilityMask(1),
        OPTIX_RAY_FLAG_NONE,
        0,
        2,
        0,
        p0
    );

    if (__int_as_float(p0) == -1.0f) {
        float3 bg_color = params.transmittance_buffer ? make_float3(0.0f) : make_float3(1.0f);
        if (render_implicit_slice && has_slice_color) {
            bg_color = 0.45f * slice_color + 0.55f * bg_color;
        }
        params.frame_buffer[idx_ray.y * params.width + idx_ray.x] = make_color(bg_color);
        params.depth_buffer[idx_ray.y * params.width + idx_ray.x] = ray_depth;
        if (params.transmittance_buffer) {
            params.transmittance_buffer[idx_ray.y * params.width + idx_ray.x] = 1.0f;
        }
        return;
    }

    tenter = __int_as_float(p0);
    if (tenter < texit) {
        float tbuffer = tenter;
        while (tbuffer < texit && transmittance > TRANSMITTANCE_EPSILON) {
            const float dt_dist = fmaxf(tbuffer / 1024.0f, DT);
            const float coeff_transmittance = pow(transmittance, -0.33f);
            dt = fminf(dt_dist * coeff_transmittance, 4.0f * DT);
            slab_spacing = dt * BUFFER_SIZE;

            unsigned int slab_count = 0;
            const float t_min_slab = tbuffer;
            const float t_max_slab = tbuffer + slab_spacing;

            if (t_max_slab > tenter) {
                float buffer[(BUFFER_SIZE + 1) * 5] = {0.0f};
                optixTrace(
                    params.trav_handle,
                    ray_origin,
                    ray_direction,
                    t_min_slab,
                    t_max_slab,
                    0.0f,
                    OptixVisibilityMask(1),
                    OPTIX_RAY_FLAG_NONE,
                    1,
                    2,
                    1,
                    slab_count
                );

                if (slab_count == 0) {
                    tbuffer += slab_spacing;
                    unsigned int next_tbuffer;
                    optixTrace(
                        params.trav_handle,
                        ray_origin,
                        ray_direction,
                        tbuffer,
                        texit,
                        0.0f,
                        OptixVisibilityMask(1),
                        OPTIX_RAY_FLAG_NONE,
                        0,
                        2,
                        0,
                        next_tbuffer
                    );
                    if (__int_as_float(next_tbuffer) == -1.0f) {
                        break;
                    }
                    tbuffer = __int_as_float(next_tbuffer);
                    continue;
                }

                colorBlending(
                    idx_ray_flatten,
                    slab_count,
                    tbuffer,
                    ray_origin,
                    ray_direction,
                    dt,
                    buffer,
                    ray_color,
                    transmittance,
                    ray_depth
                );
            }
            tbuffer += slab_spacing;
        }
        const float3 bg_color = params.transmittance_buffer ? make_float3(0.0f) : make_float3(1.0f);
        ray_color += transmittance * bg_color;
        if (render_implicit_slice && has_slice_color) {
            ray_color = 0.45f * slice_color + 0.55f * ray_color;
        }
        params.frame_buffer[idx_ray.y * params.width + idx_ray.x] = make_color(ray_color);
        if (params.transmittance_buffer) {
            params.transmittance_buffer[idx_ray.y * params.width + idx_ray.x] = transmittance;
        }
    } else {
        float3 bg_color = params.transmittance_buffer ? make_float3(0.0f) : make_float3(1.0f);
        if (render_implicit_slice && has_slice_color) {
            bg_color = 0.45f * slice_color + 0.55f * bg_color;
        }
        params.frame_buffer[idx_ray.y * params.width + idx_ray.x] = make_color(bg_color);
        if (params.transmittance_buffer) {
            params.transmittance_buffer[idx_ray.y * params.width + idx_ray.x] = 1.0f;
        }
    }

    params.depth_buffer[idx_ray.y * params.width + idx_ray.x] = ray_depth;
}

extern "C" __global__ void __miss__ms_ah()
{
}

extern "C" __global__ void __anyhit__ah()
{
    const unsigned int num_primitives = optixGetPayload_0();
    if (num_primitives >= params.max_prim_slice) {
        const uint3 idx = optixGetLaunchIndex();
        params.hit_overflow[idx.y * params.width + idx.x] = 1u;
        optixTerminateRay();
        return;
    }

    const uint3 idx = optixGetLaunchIndex();
    const unsigned int idx_ray_flatten = idx.y * params.width + idx.x;
    const unsigned int current_sphere_idx = optixGetPrimitiveIndex();
    params.hit_sphere_idx[idx_ray_flatten * params.max_prim_slice + num_primitives] = current_sphere_idx;

    optixSetPayload_0(num_primitives + 1);
    optixIgnoreIntersection();
}

extern "C" __global__ void __miss__ms_ch()
{
    optixSetPayload_0(__float_as_int(-1.0f));
    optixSetPayload_1(0xffffffffu);
}

extern "C" __global__ void __closesthit__ch()
{
    float t = optixGetRayTmax();
    optixSetPayload_0(__float_as_int(t));
    optixSetPayload_1(optixGetPrimitiveIndex());
}
