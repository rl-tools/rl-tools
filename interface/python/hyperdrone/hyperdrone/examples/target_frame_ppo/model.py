"""Asymmetric CostVolumeActor and PrivilegedCritic networks in PyTorch."""
import math
import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

from einops import rearrange, repeat
import torch
import torch.nn as nn
import torch.nn.functional as F


def orthogonal_init(layer: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def patch5_desc(x: torch.Tensor) -> torch.Tensor:
    p = F.pad(x, (1, 1, 1, 1), mode="replicate")
    c = x * (0.40 / 3.0)
    u = p[:, :, :-2, 1:-1] * (0.15 / 3.0)
    d = p[:, :, 2:, 1:-1] * (0.15 / 3.0)
    l = p[:, :, 1:-1, :-2] * (0.15 / 3.0)
    r = p[:, :, 1:-1, 2:] * (0.15 / 3.0)
    return torch.cat([c, u, d, l, r], dim=1)


def ms_sim(dist: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(dist)
    for sc in (1.5, 6.0, 24.0, 96.0, 384.0):
        out = out + torch.sigmoid(-sc * dist)
    return 0.4 * out


def shifted_sim(pa: torch.Tensor, pb: torch.Tensor, offsets: list[tuple[int, int]]) -> torch.Tensor:
    _, _, H, W = pa.shape
    max_dy = max(abs(dy) for dy, _ in offsets)
    max_dx = max(abs(dx) for _, dx in offsets)
    pb_pad = F.pad(pb, (max_dx, max_dx, max_dy, max_dy), mode="constant", value=0.0)
    valid = F.pad(torch.ones((1, 1, H, W), device=pa.device, dtype=pa.dtype), (max_dx, max_dx, max_dy, max_dy), mode="constant", value=0.0)
    sims = []
    for dy, dx in offsets:
        y0, x0 = max_dy + dy, max_dx + dx
        sub = pb_pad[:, :, y0 : y0 + H, x0 : x0 + W]
        vm = valid[:, :, y0 : y0 + H, x0 : x0 + W]
        dist = (pa - sub).abs().sum(dim=1, keepdim=True)
        sims.append(ms_sim(dist) * vm)
    return torch.cat(sims, dim=1)


_GRID5 = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)]
_GRID3 = [(dy, dx) for dy in range(-1, 2) for dx in range(-1, 2)]
_WIDE_OFFS = [(0, -6), (0, -5), (0, -4), (0, -3), (0, 3), (0, 4), (0, 5), (0, 6), (-3, 0), (3, 0)]
_CORNER_OFFS = [(dy, dx) for dy in (-2, -1, 1, 2) for dx in (-4, -3, 3, 4)]
_MID_EXTRA_OFFS = _WIDE_OFFS + _CORNER_OFFS
_COARSE_OFFS = _GRID5 + [(0, -4), (0, -3), (0, 3), (0, 4)]


@torch.compile
def build_cost_volume(obs_hwc: torch.Tensor, stack_n: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, W, _ = obs_hwc.shape
    x = rearrange(obs_hwc, "b h w c -> b c h w").clamp(0.0, 2.0) * 2.0 - 1.0
    cur = x[:, 0:3]
    prev = x[:, 3 * (stack_n - 1) : 3 * stack_n]
    tgt = x[:, 3 * stack_n : 3 * (stack_n + 1)]

    a0 = rearrange(torch.stack([cur, tgt], dim=1), "b two c h w -> (b two) c h w")
    b0 = rearrange(torch.stack([tgt, cur], dim=1), "b two c h w -> (b two) c h w")
    a2, b2 = F.avg_pool2d(a0, 2, 2), F.avg_pool2d(b0, 2, 2)
    a4, b4 = F.avg_pool2d(a2, 2, 2), F.avg_pool2d(b2, 2, 2)
    a8, b8 = F.avg_pool2d(a4, 2, 2), F.avg_pool2d(b4, 2, 2)

    s0 = F.avg_pool2d(shifted_sim(patch5_desc(a0), patch5_desc(b0), _GRID5), 4, 4)
    s2 = F.avg_pool2d(shifted_sim(patch5_desc(a2), patch5_desc(b2), _GRID5), 2, 2)
    pa4, pb4 = patch5_desc(a4), patch5_desc(b4)
    s4 = shifted_sim(pa4, pb4, _GRID5)

    c2_cur, c2_prev = F.avg_pool2d(cur, 2, 2), F.avg_pool2d(prev, 2, 2)
    mot = repeat(F.avg_pool2d(shifted_sim(patch5_desc(c2_cur), patch5_desc(c2_prev), _GRID3), 2, 2), "b c h w -> (b two) c h w", two=2)

    H4, W4 = H // 4, W // 4
    cy4 = repeat(torch.linspace(-1.0, 1.0, H4, device=x.device, dtype=x.dtype), "h -> n 1 h w", n=2 * B, w=W4)
    cx4 = repeat(torch.linspace(-1.0, 1.0, W4, device=x.device, dtype=x.dtype), "w -> n 1 h w", n=2 * B, h=H4)
    sw_sc = shifted_sim(pa4, pb4, _MID_EXTRA_OFFS)
    cv_mid = torch.cat([s0, s2, s4, mot, cy4, cx4, sw_sc], dim=1)

    H8, W8 = H // 8, W // 8
    s8 = shifted_sim(patch5_desc(a8), patch5_desc(b8), _COARSE_OFFS)
    cy8 = repeat(torch.linspace(-1.0, 1.0, H8, device=x.device, dtype=x.dtype), "h -> n 1 h w", n=2 * B, w=W8)
    cx8 = repeat(torch.linspace(-1.0, 1.0, W8, device=x.device, dtype=x.dtype), "w -> n 1 h w", n=2 * B, h=H8)
    z8 = torch.zeros((2 * B, 1, H8, W8), device=x.device, dtype=x.dtype)
    cv_coarse = torch.cat([s8, cy8, cx8, z8], dim=1)
    return cv_mid, cv_coarse


def extract_privileged_features(priv: torch.Tensor, ep_steps: torch.Tensor, max_steps: int, prev_action: torch.Tensor) -> torch.Tensor:
    px, py, pz = priv[:, 0], priv[:, 1], priv[:, 2]
    cy, sy = priv[:, 3], priv[:, 6]
    yaw = torch.atan2(sy, cy)
    vwx, vwy, vwz = priv[:, 12], priv[:, 13], priv[:, 14]
    wz = priv[:, 17]
    bx = -(cy * px + sy * py)
    by = sy * px - cy * py
    bz = -pz
    dist = torch.sqrt(px * px + py * py + pz * pz)
    vbx = cy * vwx + sy * vwy
    vby = -sy * vwx + cy * vwy
    rem_t = 1.0 - ep_steps.to(priv.dtype) / float(max_steps)
    feats = torch.stack([px, py, pz, bx, by, bz, cy, sy, yaw, dist, yaw.abs(), vbx, vby, vwz, wz, 1.0 - px.abs(), 1.0 - py.abs(), 1.0 - pz.abs(), rem_t], dim=-1)
    return torch.cat([feats, prev_action], dim=-1)


class CostVolumeActor(nn.Module):
    def __init__(self, height: int, width: int, stack_n: int, hidden_dim: int = 256, init_log_std: float = -1.35, use_prev_action: bool = True):
        super().__init__()
        self.height = height
        self.width = width
        self.stack_n = stack_n
        self.use_prev_action = use_prev_action
        self.m0 = orthogonal_init(nn.Conv2d(112, 48, kernel_size=1, stride=1, padding=0))
        self.ms = orthogonal_init(nn.Conv2d(48, 48, kernel_size=3, stride=1, padding=1))
        self.m1 = orthogonal_init(nn.Conv2d(48, 48, kernel_size=3, stride=2, padding=1))
        self.c0 = orthogonal_init(nn.Conv2d(32, 16, kernel_size=1, stride=1, padding=0))
        self.top = orthogonal_init(nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1))

        th = (height // 8 + 2 - 3) // 2 + 1
        tw = (width // 8 + 2 - 3) // 2 + 1
        flat_dim = 64 * th * tw + (4 if use_prev_action else 0)

        self.fc1 = orthogonal_init(nn.Linear(flat_dim, hidden_dim))
        self.ln1 = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.fc2 = orthogonal_init(nn.Linear(hidden_dim, hidden_dim))
        self.ln2 = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.mean_head = orthogonal_init(nn.Linear(hidden_dim, 4), gain=0.01)
        self.aux_head = orthogonal_init(nn.Linear(hidden_dim, 4), gain=0.5)
        self.log_std = nn.Parameter(torch.full((4,), float(init_log_std)))

    def forward_cv(self, cv_mid: torch.Tensor, cv_coarse: torch.Tensor, prev_action: torch.Tensor | None = None, forward_aux: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        m = F.silu(self.m1(F.silu(self.ms(F.silu(self.m0(cv_mid))))))
        c = F.silu(self.c0(cv_coarse))
        top = F.silu(self.top(torch.cat([m, c], dim=1))).flatten(1)
        if self.use_prev_action:
            if prev_action is None:
                pa_signed = torch.zeros((top.shape[0], 4), device=top.device, dtype=top.dtype)
            else:
                pa_signed = torch.stack([prev_action, -prev_action], dim=1).reshape(-1, 4).to(top.dtype)
            top = torch.cat([top, pa_signed], dim=1)
        h1 = F.silu(self.ln1(self.fc1(top)))
        h2 = F.silu(self.ln2(self.fc2(h1)))
        raw_mean = self.mean_head(h2).view(-1, 2, 4)
        mean = (0.5 * (raw_mean[:, 0] - raw_mean[:, 1])).to(torch.float32)
        if not forward_aux:
            return mean, None
        raw_aux = self.aux_head(h2).view(-1, 2, 4)
        aux = (0.5 * (raw_aux[:, 0] - raw_aux[:, 1])).to(torch.float32)
        return mean, aux

    def forward(self, obs_hwc: torch.Tensor, prev_action: torch.Tensor | None = None, forward_aux: bool = False) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            cv_mid, cv_coarse = build_cost_volume(obs_hwc, self.stack_n)
        mean, aux = self.forward_cv(cv_mid, cv_coarse, prev_action=prev_action, forward_aux=forward_aux)
        return mean, aux, cv_mid, cv_coarse


class PrivilegedCritic(nn.Module):
    def __init__(self, in_dim: int = 23, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            orthogonal_init(nn.Linear(in_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim, eps=1e-5),
            nn.SiLU(),
            orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim, eps=1e-5),
            nn.SiLU(),
            orthogonal_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim, eps=1e-5),
            nn.SiLU(),
            orthogonal_init(nn.Linear(hidden_dim, 1), gain=1.0),
        )

    def forward(self, priv_feat: torch.Tensor) -> torch.Tensor:
        return self.net(priv_feat).squeeze(-1)


class ActorCritic(nn.Module):
    def __init__(self, height: int, width: int, stack_n: int, actor_hidden: int = 256, critic_hidden: int = 256, init_log_std: float = -1.35, use_prev_action: bool = True):
        super().__init__()
        self.actor = CostVolumeActor(height, width, stack_n, hidden_dim=actor_hidden, init_log_std=init_log_std, use_prev_action=use_prev_action)
        self.critic = PrivilegedCritic(in_dim=23, hidden_dim=critic_hidden)
