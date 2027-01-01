import math

import torch
import torch.nn.functional as F
from torch import nn

try:
    import tinycudann as tcnn
except ImportError:
    tcnn = None


class NeuralBackground(nn.Module):
    def __init__(
        self,
        background_type="outside_tcnn",
        resolution=64,
        n_samples=8,
        outside_radius=1.0,
        outside_depth=4.0,
        hidden_dim=64,
        num_layers=2,
        num_frequencies=4,
    ):
        super().__init__()
        self.background_type = str(background_type)
        self.resolution = int(resolution)
        self.n_samples = int(n_samples)
        self.outside_radius = float(outside_radius)
        self.outside_depth = float(outside_depth)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_frequencies = int(num_frequencies)

        if self.background_type == "texture":
            if self.resolution < 4:
                raise ValueError("Neural background resolution must be at least 4")
            self.texture_logits = nn.Parameter(torch.zeros(1, 3, self.resolution, 2 * self.resolution))
        elif self.background_type == "outside_tcnn":
            if tcnn is None:
                raise ImportError("tinycudann is required for background_type='outside_tcnn'")
            if self.n_samples < 1:
                raise ValueError("outside_tcnn requires at least one sample")
            self.net = tcnn.NetworkWithInputEncoding(
                n_input_dims=7,
                n_output_dims=4,
                encoding_config={
                    "otype": "Frequency",
                    "n_frequencies": self.num_frequencies,
                },
                network_config={
                    "otype": "FullyFusedMLP",
                    "activation": "ReLU",
                    "output_activation": "None",
                    "n_neurons": self.hidden_dim,
                    "n_hidden_layers": self.num_layers,
                },
            )
        else:
            raise ValueError(f"Unsupported neural background type: {self.background_type}")

    def forward(self, ray_dirs, ray_origins=None):
        if self.background_type == "texture":
            return self._forward_texture(ray_dirs)
        return self._forward_outside_tcnn(ray_dirs, ray_origins)

    def _forward_texture(self, ray_dirs):
        ray_dirs = F.normalize(ray_dirs, dim=-1)
        x, y, z = ray_dirs.unbind(dim=-1)

        u = torch.atan2(x, z) / (2.0 * math.pi) + 0.5
        v = torch.asin(y.clamp(-1.0, 1.0)) / math.pi + 0.5
        grid = torch.stack((2.0 * u - 1.0, 1.0 - 2.0 * v), dim=-1).view(1, -1, 1, 2)

        colors = F.grid_sample(
            torch.sigmoid(self.texture_logits),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return colors.view(3, -1).transpose(0, 1)

    def _forward_outside_tcnn(self, ray_dirs, ray_origins):
        if ray_origins is None:
            raise ValueError("ray_origins is required for outside_tcnn neural background")

        ray_dirs = F.normalize(ray_dirs, dim=-1)
        ray_origins = ray_origins.expand_as(ray_dirs)
        t_start = self._ray_sphere_exit(ray_origins, ray_dirs).clamp_min(1e-4)
        z_vals = self._sample_outside_inverse_depth(t_start, ray_dirs.dtype)
        if self.n_samples > 1:
            dists = z_vals[:, 1:] - z_vals[:, :-1]
            dists = torch.cat([dists, dists[:, -1:]], dim=-1)
        else:
            dists = torch.full_like(z_vals, t_start[:, None] / max(self.n_samples, 1))

        mid_z_vals = z_vals + 0.5 * dists
        pts = ray_origins[:, None, :] + ray_dirs[:, None, :] * mid_z_vals[..., None]
        dist_to_center = torch.linalg.norm(pts, dim=-1, keepdim=True).clamp_min(1.0)
        inv_sphere_pts = torch.cat([pts / dist_to_center, 1.0 / dist_to_center], dim=-1)
        dirs = ray_dirs[:, None, :].expand(-1, self.n_samples, -1)
        model_inputs = torch.cat([inv_sphere_pts, dirs], dim=-1)

        # Frequency encoding is centered around zero more naturally when fed [-1, 1].
        raw = self.net(model_inputs.reshape(-1, 7).contiguous()).float().reshape(-1, self.n_samples, 4)
        raw_density = raw[..., 0]
        colors = torch.sigmoid(raw[..., 1:])
        if self.n_samples > 1:
            density = torch.cat(
                [0.5 * (raw_density[:, :-1] + raw_density[:, 1:]), raw_density[:, -1:]],
                dim=1,
            )
        else:
            density = raw_density
        alpha = 1.0 - torch.exp(-F.softplus(density, beta=4) * dists)
        transmittance = torch.cumprod(
            torch.cat([torch.ones_like(alpha[:, :1]), 1.0 - alpha + 1e-7], dim=-1),
            dim=-1,
        )[:, :-1]
        weights = alpha * transmittance
        return (weights[..., None] * colors).sum(dim=1)

    def _sample_outside_inverse_depth(self, t_start, dtype):
        # Match the NeuS/fast_dipole_sums outside parameterization: uniform samples in
        # inverse depth, mapped to metric distances after the foreground far bound.
        if self.n_samples == 1:
            inv_depth = torch.full((1,), 0.5, device=t_start.device, dtype=dtype)
        else:
            inv_depth = torch.linspace(
                1e-3,
                1.0 - 1.0 / (self.n_samples + 1.0),
                self.n_samples,
                device=t_start.device,
                dtype=dtype,
            )
            mids = 0.5 * (inv_depth[1:] + inv_depth[:-1])
            upper = torch.cat([mids, inv_depth[-1:]], dim=0)
            lower = torch.cat([inv_depth[:1], mids], dim=0)
            if self.training:
                t_rand = torch.rand(t_start.shape[0], self.n_samples, device=t_start.device, dtype=dtype)
                inv_depth = lower[None, :] + (upper - lower)[None, :] * t_rand
            else:
                inv_depth = 0.5 * (lower + upper)
        inv_depth = torch.flip(inv_depth, dims=[-1])
        z_vals = t_start[:, None] / inv_depth
        return z_vals + 1.0 / max(self.n_samples, 1)

    def _ray_sphere_exit(self, ray_origins, ray_dirs):
        radius = self.outside_radius
        b = torch.sum(ray_origins * ray_dirs, dim=-1)
        c = torch.sum(ray_origins * ray_origins, dim=-1) - radius * radius
        disc = (b * b - c).clamp_min(0.0)
        t_exit = -b + torch.sqrt(disc)
        return t_exit.clamp_min(0.0)


def make_background_payload(model, optimizer=None):
    if model is None:
        return None

    payload = {
        "type": model.background_type,
        "state_dict": model.state_dict(),
        "resolution": model.resolution,
        "n_samples": model.n_samples,
        "outside_radius": model.outside_radius,
        "outside_depth": model.outside_depth,
        "hidden_dim": model.hidden_dim,
        "num_layers": model.num_layers,
        "num_frequencies": model.num_frequencies,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    return payload


def load_background_from_payload(payload, device):
    if not payload:
        return None

    state_dict = payload.get("state_dict", {})
    background_type = payload.get("type")
    if background_type is None:
        background_type = "texture" if "texture_logits" in state_dict else "outside_tcnn"

    model = NeuralBackground(
        background_type=background_type,
        resolution=payload.get("resolution", state_dict.get("texture_logits", torch.empty(1, 3, 64, 128)).shape[-2]),
        n_samples=payload.get("n_samples", 8),
        outside_radius=payload.get("outside_radius", 1.0),
        outside_depth=payload.get("outside_depth", 4.0),
        hidden_dim=payload.get("hidden_dim", 64),
        num_layers=payload.get("num_layers", 2),
        num_frequencies=payload.get("num_frequencies", 4),
    ).to(device)
    model.load_state_dict(state_dict)
    return model
