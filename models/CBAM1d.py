import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        mid = max(in_channels // reduction, 1)
        # Shared MLP implemented with 1x1 convs
        self.mlp = nn.Sequential(
            nn.Conv1d(in_channels, mid, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid, in_channels, kernel_size=1, bias=True)
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, L)
        avg = self.avg_pool(x)   # (B, C, 1)
        maxp = self.max_pool(x)  # (B, C, 1)
        avg_out = self.mlp(avg)  # (B, C, 1)
        max_out = self.mlp(maxp) # (B, C, 1)
        out = avg_out + max_out
        scale = self.sigmoid(out)  # (B, C, 1)
        return x * scale ,scale  # broadcast along length

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd"
        padding = (kernel_size - 1) // 2
        # conv reduces channel=2 -> channel=1 attention map over length
        self.conv = nn.Conv1d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, C, L)
        # compute channel-wise pooled descriptors (along channel dim)
        avg_out = torch.mean(x, dim=1, keepdim=True)  # (B,1,L)
        max_out,_ = torch.max(x, dim=1, keepdim=True) # (B,1,L)
        cat = torch.cat([avg_out, max_out], dim=1)    # (B,2,L)
        attn = self.conv(cat)                         # (B,1,L)
        scale = self.sigmoid(attn)                    # (B,1,L)
        return x * scale ,scale  # broadcast along channel

class CBAM(nn.Module):
    def __init__(self, in_channels, reduction=8, spatial_kernel_size=3, channel_first=True):
        super().__init__()
        self.channel_attn = ChannelAttention(in_channels, reduction=reduction)
        self.spatial_attn = SpatialAttention(kernel_size=spatial_kernel_size)
        self.channel_first = channel_first

    def forward(self, x):
        # x: (B, C, L)
        if self.channel_first:
            x, ch_scale = self.channel_attn(x)
            x, sp_scale = self.spatial_attn(x)
        else:
            x, sp_scale = self.spatial_attn(x)
            x, ch_scale = self.channel_attn(x)
        scale = ch_scale * sp_scale

        return scale


class DWGatedConv1d(nn.Module):
    def __init__(self, in_channels, kernel_size, stride=1, padding=None,
                 bias=False, activation='sigmoid', init_mode='derivative', freeze_kernels=False):
        super().__init__()
        if padding is None:
            padding = (kernel_size - 1) // 2
        self.in_channels = in_channels
        self.k = kernel_size
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size,
                                   stride=stride, padding=padding, groups=in_channels, bias=bias)
        self.activation = torch.sigmoid if activation == 'sigmoid' else torch.tanh
        self.init_kernels(mode=init_mode)
        if freeze_kernels:
            for p in self.depthwise.parameters():
                p.requires_grad = False

    def init_kernels(self, mode='random'):
        C = self.in_channels
        K = self.k
        W = self.depthwise.weight.data  # shape (C,1,K)
        if mode == 'random':
            nn.init.kaiming_normal_(W, nonlinearity='linear')
            # make zero-mean per kernel
            W -= W.mean(dim=-1, keepdim=True)
        elif mode == 'derivative':
            # simple derivative kernel [-1, 0, 1] or generalized for K
            if K == 3:
                base = torch.tensor([-1., 0., 1.])
                base = base.view(1, 1, -1)
                W.copy_(base.repeat(C, 1, 1))
            else:
                # linear ramp derivative: kernel centered with negative left, positive right
                half = (K - 1) // 2
                vec = np.arange(-half, half+1, dtype=np.float32)
                vec = vec - vec.mean()
                vec = vec / (np.linalg.norm(vec) + 1e-12)
                base = torch.tensor(vec).view(1,1,-1)
                W.copy_(base.repeat(C, 1, 1))
        elif mode == 'gaussian':
            x = np.arange(K) - (K-1)/2.0
            sigma = max(0.5, K/6.0)
            g = np.exp(-0.5*(x/sigma)**2).astype(np.float32)
            g = g / g.sum()
            g = g - g.mean()
            g = g / (np.linalg.norm(g) + 1e-12)
            base = torch.tensor(g).view(1,1,-1)
            W.copy_(base.repeat(C, 1, 1))
        else:
            raise ValueError("Unknown init mode")
        # optional bias zero
        if self.depthwise.bias is not None:
            self.depthwise.bias.data.zero_()

    def forward(self, x):
        C = x.mean(dim=(0,2), keepdim=True)
        conv_out = self.depthwise(x)  # (B, C, L)
        C_out = conv_out.mean(dim=(0,2), keepdim=True)

        diff = (C - C_out).squeeze(0).squeeze(-1)   # (C,)
        weight = F.softmax(diff, dim=0)                 # (C,)
        scaled = C_out * weight.view(1, -1, 1)           # (1,C,1)
        gate = self.activation(scaled)              # (1,C,1)
        out = conv_out * gate                   # broadcast over (B,C,L)
        return out
