#pragma once
#define BUFFER_SIZE 16
#define DT 0.005f
#define PI 3.14159265358979323846f

namespace sphere {
struct SphereHitGroupData { float3* positions; float* radii; float3* beta_vec; };
}

struct Params {
    unsigned int ray_count;
    unsigned int max_prim_slice;
    float3 bbox_min;
    float3 bbox_max;
    float residual_tolerance;
    float global_scale;
    float* factor_a;
    float* factor_b;
    float3* positions;
    float* radii;
    float3* normals;
    float3* ray_origins;
    float3* ray_directions;
    int* hit_prim_idx;
    float3* roots;
    float* root_t;
    float* residuals;
    unsigned int* valid;
    unsigned int* overflow;
    OptixTraversableHandle handle;
};
