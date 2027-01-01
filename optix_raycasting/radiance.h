#pragma once

// Multiplier of the Gaussian in the normalized color blend. The implicit
// field and its derivatives use a and b in both modes.
static __forceinline__ __device__ float radianceFactor(float a, float b)
{
#ifdef HERMITE_DECOUPLED_RADIANCE
    return 1.0f;  // Paper, Eq. 11
#else
    return a * a + (b * b) * 0.5f;  // Supplement, Eqs. 17 and 25
#endif
}

static __forceinline__ __device__ void accumulateRadianceGradient(
    float a, float b, float d_rho, float& d_a, float& d_b)
{
#ifndef HERMITE_DECOUPLED_RADIANCE
    d_a += d_rho * 2.0f * a;
    d_b += d_rho * b;
#endif
}
