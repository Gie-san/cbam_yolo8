import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_divisible(v, min_value=8):
    if min_value is None:
        min_value = 1
    new_v = max(min_value, int(v + min_value / 2) // min_value * min_value)
    if new_v < 0.9 * v:
        new_v += min_value
    return new_v


class HSigmoid(nn.Module):
    def forward(self, x):
        return F.relu6(x + 3, inplace=True) / 6


class DropPath(nn.Module):
    """Stochastic depth per sample (when applied in main path of residual blocks)."""
    def __init__(self, drop_prob: float = 0.):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if not self.training or self.drop_prob == 0.:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x / keep * mask

# -------------------------
# Channel Attention
# -------------------------
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16, pool_types=('avg', 'max', 'lse'), act='relu'):
        super().__init__()
        mid_channels = max(1, channels // reduction)

        # Shared MLP
        if act == 'relu':
            activation = nn.ReLU(inplace=True)
        elif act == 'silu':
            activation = nn.SiLU(inplace=True)
        elif act == 'mlp':  # your custom option
            activation = nn.GELU()
        else:
            activation = nn.ReLU(inplace=True)

        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid_channels, 1, bias=False),
            activation,
            nn.Conv2d(mid_channels, channels, 1, bias=False)
        )

        self.pool_types = pool_types

    def forward(self, x):
        out = 0
        for pool_type in self.pool_types:
            if pool_type == 'avg':
                pool = F.adaptive_avg_pool2d(x, 1)
            elif pool_type == 'max':
                pool = F.adaptive_max_pool2d(x, 1)
            elif pool_type == 'lse':
                pool = torch.logsumexp(x.view(x.size(0), x.size(1), -1), dim=-1).unsqueeze(-1).unsqueeze(-1)
            else:
                continue
            out += self.mlp(pool)
        scale = torch.sigmoid(out)
        return x * scale


# -------------------------
# Spatial Attention
# -------------------------
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        attn = torch.sigmoid(self.conv(x_cat))
        return x * attn


# -------------------------
# Extended CBAM
# -------------------------
class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, pool_types=('avg','max','lse'),
                 act='relu', sa_kernel=7, drop_prob=0.0, gate='sigmoid'):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction, pool_types, act)
        self.sa = SpatialAttention(sa_kernel)
        self.drop_prob = drop_prob
        self.gate = gate

    def forward(self, x):
        if self.drop_prob > 0 and self.training:
            if torch.rand(1).item() < self.drop_prob:
                return x
            
        # print(f"[CBAM DEBUG] Input shape: {x.shape}")
        x = self.ca(x)
        x = self.sa(x)
        # print(f"[CBAM DEBUG] Output shape: {x.shape}")

        if self.gate == 'sigmoid':
            return torch.sigmoid(x) * x
        elif self.gate == 'identity':
            return x
        else:
            return x
