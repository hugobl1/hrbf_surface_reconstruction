#include <optix.h>

#include "vec_math.h"
#include "helpers.h"
#include "gaussians_aabb.h"

extern "C" {
__constant__ Params params;
}

static __forceinline__ __device__ void computeRay(
    const uint3 idx,
    const uint3 dim,
    float3& origin,
    float3& direction)
{
    const float idx_x = (idx.x + 0.5f) / static_cast<float>(dim.x);
    const float idx_y = (idx.y + 0.5f) / static_cast<float>(dim.y);
    const float2 pixel_idx = 2.0f * make_float2(idx_x, idx_y) - 1.0f;

    origin = params.eye;
    direction = normalize(pixel_idx.x * params.U + pixel_idx.y * params.V + params.W);
}

extern "C" __global__ void __intersection__gaussian()
{
    const unsigned int primitive_index = optixGetPrimitiveIndex();
    if (primitive_index >= params.point_count) {
        return;
    }

    const float3 ray_origin = optixGetWorldRayOrigin();
    const float3 ray_direction = optixGetWorldRayDirection();
    const float ray_tmin = optixGetRayTmin();
    const float ray_tmax = optixGetRayTmax();

    const float3 center = params.point_positions[primitive_index];
    const float radius = fmaxf(params.point_radii[primitive_index] * params.point_radius_scale, 1e-6f);
    const float3 oc = ray_origin - center;
    const float b = dot(oc, ray_direction);
    const float c = dot(oc, oc) - radius * radius;
    const float disc = b * b - c;

    if (disc <= 0.0f) {
        return;
    }

    const float root = sqrtf(disc);
    float t = -b - root;
    if (t < ray_tmin || t > ray_tmax) {
        t = -b + root;
    }

    if (t >= ray_tmin && t <= ray_tmax) {
        optixReportIntersection(t, 0);
    }
}

extern "C" __global__ void __raygen__rg()
{
    const uint3 idx = optixGetLaunchIndex();

    if (params.point_count == 0u || params.point_trav_handle == 0) {
        // In standalone support-point mode, explicitly clear pixels instead
        // of leaving the previous checkpoint's frame visible.
        if (params.surface_shading == 3u) {
            const unsigned int pixel = idx.y * params.width + idx.x;
            params.frame_buffer[pixel] = make_color(make_float3(1.0f));
            if (params.depth_buffer) {
                params.depth_buffer[pixel] = 0.0f;
            }
        }
        return;
    }

    const uint3 dim = optixGetLaunchDimensions();

    float3 ray_origin, ray_direction;
    computeRay(idx, dim, ray_origin, ray_direction);

    unsigned int hit_t = 0;
    unsigned int hit_prim = 0xffffffffu;
    optixTrace(
        params.point_trav_handle,
        ray_origin,
        ray_direction,
        0.0f,
        1e16f,
        0.0f,
        OptixVisibilityMask(1),
        OPTIX_RAY_FLAG_NONE,
        0,
        2,
        0,
        hit_t,
        hit_prim
    );

    if (__int_as_float(hit_t) == -1.0f || hit_prim == 0xffffffffu) {
        if (params.surface_shading == 3u) {
            const unsigned int pixel = idx.y * params.width + idx.x;
            params.frame_buffer[pixel] = make_color(make_float3(1.0f));
            if (params.depth_buffer) {
                params.depth_buffer[pixel] = 0.0f;
            }
        }
        return;
    }

    const float t = __int_as_float(hit_t);
    const float3 hit_point = ray_origin + t * ray_direction;
    const float3 center = params.point_positions[hit_prim];
    const float radius = fmaxf(params.point_radii[hit_prim] * params.point_radius_scale, 1e-6f);
    const float3 normal = normalize((hit_point - center) / radius);
    const float diffuse = fmaxf(0.0f, dot(normal, -1.0f * ray_direction));
    const float shade = 0.25f + 0.75f * diffuse;

    float3 color = make_float3(
        params.point_colors[hit_prim * 3 + 0],
        params.point_colors[hit_prim * 3 + 1],
        params.point_colors[hit_prim * 3 + 2]
    );
    color.x = fminf(1.0f, fmaxf(0.0f, color.x));
    color.y = fminf(1.0f, fmaxf(0.0f, color.y));
    color.z = fminf(1.0f, fmaxf(0.0f, color.z));
    if (params.point_source == 0u) {
        color *= shade;
    }

    const unsigned int pixel = idx.y * params.width + idx.x;
    params.frame_buffer[pixel] = make_color(color);
    if (params.depth_buffer) {
        params.depth_buffer[pixel] = t;
    }
}

extern "C" __global__ void __miss__ms_ah()
{
}

extern "C" __global__ void __anyhit__ah()
{
}

extern "C" __global__ void __miss__ms_ch()
{
    optixSetPayload_0(__float_as_int(-1.0f));
    optixSetPayload_1(0xffffffffu);
}

extern "C" __global__ void __closesthit__ch()
{
    optixSetPayload_0(__float_as_int(optixGetRayTmax()));
    optixSetPayload_1(optixGetPrimitiveIndex());
}
