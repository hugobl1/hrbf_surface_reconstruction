#include <optix.h>

#include "vec_math.h"
#include "helpers.h"
#include "gaussians_aabb.h"
#include "radiance.h"

#define PI 3.14159265358979323846f
#define ROOT_SAMPLE_COUNT 64
#define ROOT_REFINE_ITERS 12
#define WEIGHT_EPS 1e-8f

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

    // BVH proxy: sphere of radius 3 * primitive radius.
    const float3 center = hit_group_data->positions[primitive_index];
    const float radius = hit_group_data->radii[primitive_index] * 3.0f;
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

        // The numerically stable quadratic formula does not guarantee root1
        // is the entry root. In particular, their order flips when the ray
        // starts inside a sphere and changes direction. Sort them so support
        // membership is independent of the camera direction.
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

// Evaluates the HRBF implicit used by the previous GUI blending path:
//     F(x) = 0.5 + sum_i w_i(x) * (a_i + dot(b_i n_i, x-p_i) / r_i)
// The rendered surface is the first ray point where F(x) == 0.
// If you want the raw HRBF zero level instead, remove the +0.5f below.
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
        // The slab query is conservative: only keep supports whose 3r proxy
        // actually contains the current ray-marching sample.
        if (x2 > 9.0f * r2) {
            continue;
        }
        const float w = expf(-x2 / (2.0f * r2)) / (2.0f * PI);
        const float h = factor_a + dot(beta_vec, x) * inv_radius;
        f += w * h;
    }

    return f;
}

// Evaluates color and analytic gradient of the implicit at x_world.
static __forceinline__ __device__ void evalColorAndGradientAtPoint(
    const unsigned int idx_ray,
    const unsigned int primitive_count,
    const float3 x_world,
    float3& out_color,
    float3& out_grad)
{
    float3 color_accum = make_float3(0.0f);
    float weight_accum = 0.0f;
    float3 grad = make_float3(0.0f);

    for (unsigned int prim_iter = 0; prim_iter < primitive_count; ++prim_iter) {
        const int primitive_index = params.hit_sphere_idx[idx_ray * params.max_prim_slice + prim_iter];

        const float3 pos = params.positions[primitive_index];
        const float factor_a = params.factor_a[primitive_index];
        const float factor_b = params.factor_b[primitive_index];
        const float radius = params.radii[primitive_index];
        const float inv_radius = 1.0f / radius;
        const float inv_r2 = 1.0f / (radius * radius);
        const float3 beta_vec = factor_b * params.normals[primitive_index];

        const float3 x = x_world - pos;
        const float x2 = dot(x, x);
        if (x2 > 9.0f * radius * radius) {
            continue;
        }
        const float w = expf(-x2 * 0.5f * inv_r2) / (2.0f * PI);
        const float h = factor_a + dot(beta_vec, x) * inv_radius;

        // d/dx [w * h] = w * (beta/r - h * x/r^2)
        grad += w * (beta_vec * inv_radius - h * x * inv_r2);

        const float rho = radianceFactor(factor_a, factor_b);
        const float color_weight = w * rho;
        const float3 color_i = make_float3(
            params.color_features[primitive_index * 3 + 0],
            params.color_features[primitive_index * 3 + 1],
            params.color_features[primitive_index * 3 + 2]
        );
        color_accum += color_i * color_weight;
        weight_accum += color_weight;
    }

    out_color = (weight_accum > WEIGHT_EPS)
        ? (color_accum / weight_accum)
        : make_float3(0.8f);
    out_grad = grad;
}

static __forceinline__ __device__ bool findFirstZeroInPrimitiveSet(
    const unsigned int idx_ray,
    const unsigned int primitive_count,
    const float3 ray_origin,
    const float3 ray_direction,
    const float t0,
    const float t1,
    float& out_t)
{
    const float segment_len = t1 - t0;
    if (segment_len <= 0.0f || primitive_count == 0) {
        return false;
    }

    // March in increasing t using the primitive list collected once for this
    // slab. This is the original, simpler ray-marching path.
    const float dt = segment_len / static_cast<float>(ROOT_SAMPLE_COUNT);
    float t_prev = t0;
    float f_prev = evalImplicitAtPoint(
        idx_ray, primitive_count, ray_origin + ray_direction * t_prev);

    for (int i = 1; i <= ROOT_SAMPLE_COUNT; ++i) {
        const float t_curr = (i == ROOT_SAMPLE_COUNT) ? t1 : (t0 + dt * static_cast<float>(i));
        float f_curr = evalImplicitAtPoint(
            idx_ray, primitive_count, ray_origin + ray_direction * t_curr);

        if (f_prev == 0.0f) {
            out_t = t_prev;
            return true;
        }

        if ((f_prev < 0.0f && f_curr > 0.0f) || (f_prev > 0.0f && f_curr < 0.0f) || f_curr == 0.0f) {
            float a = t_prev;
            float b = t_curr;
            float fa = f_prev;

            // Bisection refinement.
            for (int it = 0; it < ROOT_REFINE_ITERS; ++it) {
                const float m = 0.5f * (a + b);
                const float fm = evalImplicitAtPoint(
                    idx_ray, primitive_count, ray_origin + ray_direction * m);
                if ((fa < 0.0f && fm <= 0.0f) || (fa > 0.0f && fm >= 0.0f)) {
                    a = m;
                    fa = fm;
                } else {
                    b = m;
                }
            }

            out_t = 0.5f * (a + b);
            return true;
        }
        t_prev = t_curr;
        f_prev = f_curr;
    }

    return false;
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
    const float3 t0v = (bbox_min - ray_origin) / ray_direction;
    const float3 t1v = (bbox_max - ray_origin) / ray_direction;
    const float3 tmin = fminf(t0v, t1v);
    const float3 tmax = fmaxf(t0v, t1v);
    float tenter = fmaxf(0.0f, fmaxf(tmin.x, fmaxf(tmin.y, tmin.z)));
    const float texit = fminf(tmax.x, fminf(tmax.y, tmax.z));

    const float3 bg_color = make_float3(1.0f);

    if (tenter >= texit) {
        params.frame_buffer[idx_ray.y * params.width + idx_ray.x] = make_color(bg_color);
        params.depth_buffer[idx_ray.y * params.width + idx_ray.x] = 0.0f;
        return;
    }

    // Jump to the first primitive support hit, as in the original GUI.
    unsigned int first_payload = 0;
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
        first_payload
    );

    if (__int_as_float(first_payload) == -1.0f) {
        params.frame_buffer[idx_ray.y * params.width + idx_ray.x] = make_color(bg_color);
        params.depth_buffer[idx_ray.y * params.width + idx_ray.x] = 0.0f;
        return;
    }

    float tbuffer = __int_as_float(first_payload);

    bool found = false;
    float hit_t = 0.0f;
    unsigned int hit_count = 0;

    while (tbuffer < texit) {
        // const float dt_dist = fmaxf(tbuffer / 1024.0f, DT);
        // const float dt = fminf(dt_dist, 4.0f * DT);
        const float dt=DT;
        const float slab_spacing = dt * BUFFER_SIZE;

        const float t_min_slab = tbuffer;
        const float t_max_slab = fminf(tbuffer + slab_spacing, texit);

        unsigned int primitive_count = 0;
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
            primitive_count
        );

        if (primitive_count > 0) {
            if (findFirstZeroInPrimitiveSet(
                    idx_ray_flatten,
                    primitive_count,
                    ray_origin,
                    ray_direction,
                    t_min_slab,
                    t_max_slab,
                    hit_t)) {
                found = true;
                hit_count = primitive_count;
                break;
            }
        } else {
            // Empty slab: jump to next primitive support if possible.
            unsigned int next_payload = 0;
            optixTrace(
                params.trav_handle,
                ray_origin,
                ray_direction,
                t_max_slab,
                texit,
                0.0f,
                OptixVisibilityMask(1),
                OPTIX_RAY_FLAG_NONE,
                0,
                2,
                0,
                next_payload
            );
            if (__int_as_float(next_payload) == -1.0f) {
                break;
            }
            tbuffer = __int_as_float(next_payload);
            continue;
        }

        tbuffer = t_max_slab;
    }

    if (!found) {
        params.frame_buffer[idx_ray.y * params.width + idx_ray.x] = make_color(bg_color);
        params.depth_buffer[idx_ray.y * params.width + idx_ray.x] = 0.0f;
        return;
    }

    const float3 hit_pos = ray_origin + ray_direction * hit_t;
    float3 base_color;
    float3 grad;
    evalColorAndGradientAtPoint(idx_ray_flatten, hit_count, hit_pos, base_color, grad);

    const float3 implicit_normal = normalize(grad);
    float3 normal = implicit_normal;
    // Orient the normal toward the viewer to avoid black back-facing surfaces.
    if (dot(normal, ray_direction) > 0.0f) {
        normal = -normal;
    }

    const float3 view_dir = normalize(params.eye - hit_pos);
    const float diffuse = fmaxf(dot(normal, view_dir), 0.0f);
    const float ambient = 0.18f;

    float3 shaded_color;
    if (params.surface_shading == 4u) {
        // Direct world-space visualization of the normalized implicit gradient.
        // Maps each component from [-1, 1] to [0, 1].
        shaded_color = make_float3(
            0.5f * (implicit_normal.x + 1.0f),
            0.5f * (implicit_normal.y + 1.0f),
            0.5f * (implicit_normal.z + 1.0f)
        );
    } else if (params.surface_shading == 1u) {
        // World-space neutral lighting. It deliberately does not depend on the
        // camera basis or view direction, so a fixed implicit point keeps the
        // same appearance while the camera moves.
        const float3 clay = make_float3(0.67f, 0.63f, 0.57f);
        const float3 key_dir = normalize(make_float3(0.45f, -0.35f, 0.82f));
        const float3 fill_dir = normalize(make_float3(-0.65f, 0.55f, 0.35f));
        // abs(dot) makes the material robust to globally flipped HRBF normals.
        const float key = fabsf(dot(implicit_normal, key_dir));
        const float fill = fabsf(dot(implicit_normal, fill_dir));
        const float shade = 0.25f + 0.58f * key + 0.17f * fill;
        const float3 normal_tint = make_float3(
            0.035f * implicit_normal.x,
            -0.028f * implicit_normal.y,
            0.022f * implicit_normal.z
        );
        shaded_color = clay * shade + normal_tint;
    } else {
        shaded_color = base_color * (ambient + (1.0f - ambient) * diffuse);
    }

    params.frame_buffer[idx_ray.y * params.width + idx_ray.x] = make_color(shaded_color);
    params.depth_buffer[idx_ray.y * params.width + idx_ray.x] = hit_t;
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
}

extern "C" __global__ void __closesthit__ch()
{
    const float t = optixGetRayTmax();
    optixSetPayload_0(__float_as_int(t));
}
