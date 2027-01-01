#pragma once
#define BUFFER_SIZE 16
#define DT 0.005f
#define TRANSMITTANCE_EPSILON 0.00001f
#define SIGMA_THRESHOLD 0.1f

namespace sphere {
    struct SphereHitGroupData {
        float3* positions;
        float* radii;
        float3* beta_vec; // currently used as normals by the HRBF GUI SBT
    };
}

struct Params
{
    unsigned int max_prim_slice;
    unsigned int num_prim;
    unsigned int degree_sh;
    unsigned int max_sh_degree;
    unsigned int num_sg;
    unsigned int max_sg_display;
    unsigned int surface_shading;

    float3 bbox_min;
    float3 bbox_max;

    float* factor_a;
    float* factor_b;
    float global_scale;
    float implicit_slice_offset;
    float implicit_slice_color_scale;
    unsigned int implicit_slice_overlay;
    float support_point_scale;
    unsigned int support_point_color_mode;
    unsigned int point_overlay_enabled;
    unsigned int point_source;
    unsigned int point_count;
    float point_radius_scale;
    float3* point_positions;
    float* point_radii;
    float* point_colors;
    OptixTraversableHandle point_trav_handle;

    // For HRBF GUI, this points to evaluated RGB for the current view.
    float* color_features;

    float* sph_gauss_features;
    float* bandwidth_sharpness;
    float* lobe_axis;

    float3* positions;
    float* radii;
    float3* normals;

    int* hit_sphere_idx;
    unsigned int* hit_overflow;

    uchar4* frame_buffer;
    float* depth_buffer;
    float* transmittance_buffer;

    unsigned int width;
    unsigned int height;

    float3 eye, U, V, W;
    OptixTraversableHandle trav_handle;

    int subframe_index;
};

struct MissData
{
    float3 bg_color;
};

template<unsigned int N>
static __host__ __device__ __inline__ unsigned int tea(unsigned int val0, unsigned int val1)
{
    unsigned int v0 = val0;
    unsigned int v1 = val1;
    unsigned int s0 = 0;
    for (unsigned int n = 0; n < N; n++) {
        s0 += 0x9e3779b9;
        v0 += ((v1 << 4) + 0xa341316c) ^ (v1 + s0) ^ ((v1 >> 5) + 0xc8013ea4);
        v1 += ((v0 << 4) + 0xad90777d) ^ (v0 + s0) ^ ((v0 >> 5) + 0x7e95761e);
    }
    return v0;
}

static __host__ __device__ __inline__ unsigned int lcg(unsigned int &prev)
{
    const unsigned int LCG_A = 1664525u;
    const unsigned int LCG_C = 1013904223u;
    prev = (LCG_A * prev + LCG_C);
    return prev & 0x00FFFFFF;
}

static __host__ __device__ __inline__ float rnd(unsigned int &prev)
{
    return ((float)lcg(prev) / (float)0x01000000);
}
