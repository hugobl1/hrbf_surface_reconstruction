/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include "spatial.h"
#include "simple_knn.h"

torch::Tensor
distCUDA2(const torch::Tensor& points)
{
  return distCUDAK(points, 3, false);
}

torch::Tensor
distCUDAK(const torch::Tensor& points, int k, bool kth)
{
  TORCH_CHECK(points.is_cuda(), "points must be a CUDA tensor");
  TORCH_CHECK(points.dim() == 2 && points.size(1) == 3, "points must have shape (N, 3)");
  TORCH_CHECK(points.size(0) > k, "point count must be greater than k");

  const int P = points.size(0);
  auto float_opts = points.options().dtype(torch::kFloat32);
  torch::Tensor dists = torch::full({P}, 0.0, float_opts);
  SimpleKNN::knn(
    P,
    (float3*)points.contiguous().data<float>(),
    dists.contiguous().data<float>(),
    k, kth);
  return dists;
}
