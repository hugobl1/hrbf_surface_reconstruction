#pragma once
#include <cuda_runtime.h>
#include <vector_types.h>
#include <vector_functions.h>
static __forceinline__ __device__ float3 operator+(const float3&a,const float3&b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
static __forceinline__ __device__ float3 operator-(const float3&a,const float3&b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}
static __forceinline__ __device__ float3 operator*(const float3&a,float b){return make_float3(a.x*b,a.y*b,a.z*b);}
static __forceinline__ __device__ float3 operator*(float b,const float3&a){return a*b;}
static __forceinline__ __device__ float3 operator/(const float3&a,const float3&b){return make_float3(a.x/b.x,a.y/b.y,a.z/b.z);}
static __forceinline__ __device__ float dot(const float3&a,const float3&b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static __forceinline__ __device__ float3 fminf(const float3&a,const float3&b){return make_float3(::fminf(a.x,b.x),::fminf(a.y,b.y),::fminf(a.z,b.z));}
static __forceinline__ __device__ float3 fmaxf(const float3&a,const float3&b){return make_float3(::fmaxf(a.x,b.x),::fmaxf(a.y,b.y),::fmaxf(a.z,b.z));}
static __forceinline__ __device__ float length(const float3&a){return sqrtf(dot(a,a));}
