import numpy as np
import torch
import cupy as cp

device = "cuda" if torch.cuda.is_available() else "cpu"


def regular_3d_indexes(n):
  i = np.arange(n)
  j = np.arange(n)
  k = np.arange(n)
  return np.transpose([np.tile(i, len(j)*len(k)), np.tile(np.repeat(j, len(i)), len(k)), np.repeat(k, len(i)*len(j))])


def rolling_average(p, k=100):
  p2 = np.zeros((p.shape[0]-k))
  for i in range(k):
    p2 += p[i:(p.shape[0]-k+i)]
  return p2/k


def normalize01(t, m=0, M=1):
  t = torch.minimum(t, torch.tensor(M, device=device))
  t = torch.maximum(t, torch.tensor(m, device=device))
  return t

def patchify(tensor, patch_size):
  """ patchify a tensor

  Args:
    tensor (torch tensor): tensor of shape (N,H,W,C) or (N,H,W) to patchify
    patch_size (int): size of the patch

  Returns:
    tensor_patchified (torch tensor): tensor of shape (N*H*W//patch_size**2,patch_size,patch_size,C) or (N*H*W//patch_size**2,patch_size,patch_size)
  """
  if(len(tensor.shape)==3):
    tensor_patchified = tensor.unfold(1, patch_size, patch_size).unfold(
      2, patch_size, patch_size).reshape(-1, patch_size, patch_size)
  elif(len(tensor.shape)==4):
    tensor_patchified = tensor.unfold(1, patch_size, patch_size).unfold(
      2, patch_size, patch_size).reshape(-1, 3, patch_size, patch_size).permute(0, 2, 3, 1)
  else:
    raise Exception("tensor must be of shape (N,H,W,C) or (N,H,W)")
  return tensor_patchified

def cumsum_by_group(x,idx):
  classic_cumsum=torch.cumsum(x,0)
  print("cumsum",classic_cumsum)

  # Find where idx[i-1] != idx[i]
  idx_diff=torch.where(idx[1:]-idx[:-1]!=0)[0]
  print(idx_diff)
  classic_cumsum_idx_diff=classic_cumsum[idx_diff]

  print("classic_cumsum_idx_diff",classic_cumsum_idx_diff)

  # Count the number of occurences of each idx
  idx_count=torch.bincount(idx)
  print(idx_count)
  classic_cumsum_idx_diff=torch.repeat_interleave(classic_cumsum_idx_diff,idx_count[1:],0)
  print("test",classic_cumsum_idx_diff)
  classic_cumsum_idx_diff=(torch.cat((torch.zeros(idx_count[0]),classic_cumsum_idx_diff)))
  cumsum_by_group=classic_cumsum-classic_cumsum_idx_diff
  return cumsum_by_group

def PILtoTorch(pil_image, resolution):
    resized_image_PIL = pil_image.resize(resolution)
    resized_image = torch.from_numpy(np.array(resized_image_PIL)) / 255.0
    if len(resized_image.shape) == 3:
        return resized_image.permute(2, 0, 1)
    else:
        return resized_image.unsqueeze(dim=-1).permute(2, 0, 1)
      
def cupy2torch(*args):
    """Share CuPy array storage with PyTorch tensors through DLPack."""
    return [torch.from_dlpack(x) for x in args]


def torch2cupy(*args):
    """Share detached PyTorch tensor storage with CuPy through DLPack."""
    return [cp.from_dlpack(x.detach()) for x in args]


def inverse_sigmoid(x):
    return torch.log(x/(1-x))
  
  
def build_rotation(r):
    norm = torch.sqrt(r[:,0]*r[:,0] + r[:,1]*r[:,1] + r[:,2]*r[:,2] + r[:,3]*r[:,3])

    q = r / norm[:, None]

    R = torch.zeros((q.size(0), 3, 3), device='cuda')

    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y*y + z*z)
    R[:, 0, 1] = 2 * (x*y - r*z)
    R[:, 0, 2] = 2 * (x*z + r*y)
    R[:, 1, 0] = 2 * (x*y + r*z)
    R[:, 1, 1] = 1 - 2 * (x*x + z*z)
    R[:, 1, 2] = 2 * (y*z - r*x)
    R[:, 2, 0] = 2 * (x*z - r*y)
    R[:, 2, 1] = 2 * (y*z + r*x)
    R[:, 2, 2] = 1 - 2 * (x*x + y*y)
    return R

def reduce_supersampling(target_width, tartget_height, ray_colors, factor):
    """Average each (factor_x, factor_y) block of RGB samples into one pixel.

    The strided sums update views of the input buffer in place.
    """
    factor_x, factor_y = factor
    ray_colors_sum = ray_colors[0::factor_x]
    for i in range(1, factor_x):
        ray_colors_sum += ray_colors[i::factor_x]
    ray_colors_sum = ray_colors_sum.reshape((tartget_height * factor_y, target_width, 3))

    ray_colors_mean = ray_colors_sum[0::factor_y]
    for i in range(1, factor_y):
        ray_colors_mean += ray_colors_sum[i::factor_y]
    return ray_colors_mean / (factor_x * factor_y)
