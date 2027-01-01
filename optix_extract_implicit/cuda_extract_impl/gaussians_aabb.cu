#include <optix.h>

#include "vec_math.h"
#include "helpers.h"
#include "gaussians_aabb.h"

#define PI 3.14159265358979323846f

extern "C" {
__constant__ Params params;
}

// Extraction rays point along +Z. Test the closest point of this slab
// against the support sphere before evaluating its individual samples.
extern "C" __global__ void __intersection__gaussian()
{
    const auto* data = reinterpret_cast<const sphere::SphereHitGroupData*>(optixGetSbtDataPointer());
    const unsigned int i = optixGetPrimitiveIndex();
    const float3 center = data->positions[i];
    float3 closest = optixGetWorldRayOrigin();
    closest.z = fminf(fmaxf(center.z, closest.z + optixGetRayTmin()), closest.z + optixGetRayTmax());
    const float3 delta = closest - center;
    const float r = data->radii[i];
    if (dot(delta, delta) <= 9.0f * r * r)
        optixReportIntersection(optixGetRayTmin(), 0);
}

extern "C" __global__ void __raygen__rg()
{
    const uint3 idx = optixGetLaunchIndex();
    const unsigned long long ray = idx.x + idx.y * optixGetLaunchDimensions().x;
    const float3 origin = make_float3(params.originx[idx.x], params.originy[idx.y], params.originz);
    const float3 direction = make_float3(0.0f, 0.0f, 1.0f);

    for (unsigned int z = 0; z < params.num_voxels_z; z += BUFFER_SIZE) {
        // Accumulate into a fixed number of samples, without a capped hit list.
        float field[BUFFER_SIZE] = {};
        unsigned int hi, lo;
        packPointer(field, hi, lo);
        const unsigned int start = params.voxel_start_z + z;
        optixTrace(params.handle, origin, direction,
                   start * params.delta_z, (start + BUFFER_SIZE) * params.delta_z,
                   0.0f, OptixVisibilityMask(1), OPTIX_RAY_FLAG_NONE, 0, 1, 0, hi, lo);

        for (int k = 0; k < BUFFER_SIZE; ++k)
            params.implicit_fn_values[ray * params.num_voxels_z + z + k] = 0.5f + field[k];
    }
}

extern "C" __global__ void __anyhit__ah()
{
    const auto* data = reinterpret_cast<const sphere::SphereHitGroupData*>(optixGetSbtDataPointer());
    const unsigned int i = optixGetPrimitiveIndex();
    const float r = data->radii[i];
    const float3 beta = data->beta_vec[i];
    float* field = static_cast<float*>(unpackPointer(optixGetPayload_0(), optixGetPayload_1()));
    float3 sample = optixGetWorldRayOrigin();
    sample.z += optixGetRayTmin();
    float3 delta = sample - data->positions[i];
    for (int k = 0; k < BUFFER_SIZE; ++k, delta.z += params.delta_z) {
        const float d2 = dot(delta, delta);
#ifdef HARD_SUPPORT_3R
        if (d2 > 9.0f * r * r) continue;
#endif
        const float weight = expf(-d2 / (2.0f * r * r)) / (2.0f * PI);
        field[k] += weight * (params.factor_a[i] + dot(beta, delta) / r);
    }
    optixIgnoreIntersection();
}

extern "C" __global__ void __miss__ms_ah() {}
