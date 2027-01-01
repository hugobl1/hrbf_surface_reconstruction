import cupy as cp
#Define absolute difference kernel

kernel_code = """
extern "C" __global__
void abs_diff(uchar4* a, uchar3* b, int size, bool log_scale) {
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx < size) {
        unsigned int abs_red, abs_green, abs_blue;
        float abs_mean;
        abs_red=abs(a[idx].x - b[idx].x);
        abs_green=abs(a[idx].y - b[idx].y);
        abs_blue=abs(a[idx].z - b[idx].z);
        abs_mean=(abs_red+abs_green+abs_blue)/3;
        if(log_scale){
            // log scaling for value between [0,255]
            float log_abs_mean=log(abs_mean+1.0f);
            log_abs_mean=log_abs_mean/log(256.0f);
            log_abs_mean*=255;
            abs_mean=log_abs_mean;
        }
        a[idx].x=abs_mean;
        a[idx].y=abs_mean;
        a[idx].z=abs_mean;
    }
}
"""
# Compile the kernel
abs_diff_kernel = cp.RawKernel(kernel_code, 'abs_diff')

kernel_code_copy = """
extern "C" __global__
void identity(uchar4* a, uchar3* b, int size) {
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx < size) {
        a[idx].x = b[idx].x;
        a[idx].y = b[idx].y;
        a[idx].z = b[idx].z;
        a[idx].w = 255;
    }
}
"""
copy_kernel = cp.RawKernel(kernel_code_copy, 'identity')


kernel_code_copy_normalize_depth = """
extern "C" __global__
void copy_normalize_depth(uchar4* a, float* b, float min_depth,float max_depth, int inverse_depth, int size) {
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx < size) {
        float depth=b[idx];
        float intensity = 0.0f;
        if (depth > 0.0f) {
            float normalized;
            if (inverse_depth) {
                float min_inverse = 1.0f / max_depth;
                float max_inverse = 1.0f / min_depth;
                float inverse_range = max_inverse - min_inverse;
                normalized = inverse_range > 1e-8f
                    ? ((1.0f / depth) - min_inverse) / inverse_range
                    : 1.0f;
            } else {
                float range = max_depth - min_depth;
                normalized = range > 1e-8f
                    ? 1.0f - (depth - min_depth) / range
                    : 1.0f;
            }
            intensity = fminf(fmaxf(normalized, 0.0f), 1.0f) * 255.0f;
        }
        a[idx].x = (unsigned char)intensity;
        a[idx].y = (unsigned char)intensity;
        a[idx].z = (unsigned char)intensity;
        a[idx].w = 255;
    }
}
"""

copy_normalize_depth_kernel = cp.RawKernel(kernel_code_copy_normalize_depth, 'copy_normalize_depth')


kernel_code_compose_neural_background = """
extern "C" __global__
void compose_neural_background(uchar4* image, const float* transmittance, const float* background, int size) {
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    if (idx < size) {
        float r = image[idx].x / 255.0f + transmittance[idx] * background[idx * 3 + 0];
        float g = image[idx].y / 255.0f + transmittance[idx] * background[idx * 3 + 1];
        float b = image[idx].z / 255.0f + transmittance[idx] * background[idx * 3 + 2];
        r = fminf(fmaxf(r, 0.0f), 1.0f);
        g = fminf(fmaxf(g, 0.0f), 1.0f);
        b = fminf(fmaxf(b, 0.0f), 1.0f);
        image[idx].x = (unsigned char)(r * 255.0f);
        image[idx].y = (unsigned char)(g * 255.0f);
        image[idx].z = (unsigned char)(b * 255.0f);
        image[idx].w = 255;
    }
}
"""
compose_neural_background_kernel = cp.RawKernel(
    kernel_code_compose_neural_background,
    'compose_neural_background',
)
