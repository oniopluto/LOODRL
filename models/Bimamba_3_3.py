import math
from functools import partial
from typing import Callable
from torch import Tensor
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import repeat
from timm.layers import DropPath, trunc_normal_
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
from .CoordAtt import CoordAtt
from .CBAM1d import CBAM, DWGatedConv1d
DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"

class PatchEmbed1D(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, embed_dim=96):
        super().__init__()
        self.proj = nn.Conv1d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.BatchNorm1d(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        x = self.norm(x).permute(0, 2, 1)
        return x


class PatchMerging1D(nn.Module):
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.reduction = nn.Linear(2 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(2 * dim)

    def forward(self, x):
        B, L, C = x.shape
        if L % 2 == 1:

            L_trim = L - 1
            x = x[:, :L_trim, :]
            L = L_trim

        x0 = x[:, 0::2, :]
        x1 = x[:, 1::2, :]

        x = torch.cat([x0, x1], -1)
        x = x.view(B, L // 2, 2 * C)

        x = self.norm(x)
        x = self.reduction(x)

        return x

class CNN_branch(nn.Module):
    def __init__(self, dim):
        super(CNN_branch, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels=dim, out_channels=dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(dim),
            nn.ReLU()
        )
        # conv2 和 se 未参与前向计算，但旧权重包含对应参数，保留以兼容 state_dict
        self.conv2 = nn.Sequential(
            nn.Conv1d(in_channels=dim, out_channels=dim, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(dim),
            nn.ReLU()
        )

        self.se = nn.Sequential(
            nn.Conv1d(dim, dim//2, 1, bias=False),
            nn.ReLU(),
            nn.Conv1d(dim//2, dim, 1, bias=False)
        )
        self.PWconv = nn.Sequential(
            nn.Conv1d(in_channels=dim, out_channels=dim, kernel_size=1, stride=1),
            nn.ReLU()
        )
        self.att = DWGatedConv1d(in_channels=dim, kernel_size=3)

    def forward(self, x):
        y = self.conv1(x)
        res = y
        y = self.att(y)
        y = y + res
        y = self.PWconv(y)

        return y



class BiMamba(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            d_conv=3,
            expand=2,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            dropout=0.,
            conv_bias=True,
            bias=False,
            device=None,
            dtype=None,
            selective_scan=True,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = nn.SiLU()

        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))  # (K=2, N, inner)
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))  # (K=2, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))  # (K=2, inner)
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=2, merge=True)  # (K=2, D, N)
        self.Ds = self.D_init(self.d_inner, copies=2, merge=True)  # (K=2, D, N)


        if selective_scan is None:
            self.selective_scan = selective_scan_ref
        else:
            self.selective_scan = selective_scan_fn

        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        # S4D real initialization
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    def forward_corev0(self, x: torch.Tensor):
        B, C, L = x.shape
        K = 2

        x_hwwh = x.view(B, -1, C, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)

        xs = xs.float().view(B, -1, L)  # (b, k * d, l)
        dts = dts.contiguous().float().view(B, -1, L)  # (b, k * d, l)
        Bs = Bs.float().view(B, K, -1, L)  # (b, k, d_state, l)
        Cs = Cs.float().view(B, K, -1, L)  # (b, k, d_state, l)
        Ds = self.Ds.float().view(-1)  # (k * d)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # (k * d, d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)  # (k * d)

        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        y_fwd = out_y[:, 0, :, :]  # (B, d_inner, L)
        y_rev = out_y[:, 1, :, :]
        y_bwd = torch.flip(y_rev, dims=[-1])
        return y_fwd, y_bwd

    def forward(self, x: torch.Tensor):

        B, L, C = x.shape
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        x = x.permute(0, 2, 1).contiguous()
        x = self.act(self.conv1d(x))
        y1, y2 = self.forward_corev0(x)
        assert y1.dtype == torch.float32
        y = y1 + y2
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, L, -1)
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out


def channel_shuffle(x: Tensor, groups: int) -> Tensor:
    batch_size, length, num_channels = x.size()
    channels_per_group = num_channels // groups
    x = x.view(batch_size, length, groups, channels_per_group)
    x = torch.transpose(x, 2, 3).contiguous()
    x = x.view(batch_size, length, -1)

    return x


class Conv_SSM(nn.Module):
    def __init__(
            self,
            hidden_dim: int = 0,
            drop_path: float = 0,
            norm_layer: Callable[..., torch.nn.Module] = partial(nn.LayerNorm, eps=1e-6),
            attn_drop_rate: float = 0,
            d_state: int = 16,
    ):
        super().__init__()

        self.ln_1 = norm_layer(hidden_dim // 2)
        self.self_attention = BiMamba(d_model=hidden_dim // 2, dropout=attn_drop_rate, d_state=d_state)
        self.drop_path = DropPath(drop_path)

        self.convlayer2 = CNN_branch(hidden_dim // 2)
        # cbam 未参与前向计算，保留用于兼容已有权重
        self.cbam = CBAM(in_channels=hidden_dim // 2)

    def forward(self, inputs):
        input_left, input_right = inputs.chunk(2, dim=-1)
        x_right = self.drop_path(self.self_attention(self.ln_1(input_right)))

        input_left = input_left.permute(0, 2, 1).contiguous()
        left_res = input_left

        input_left = self.convlayer2(input_left) + left_res
        input_left = input_left.permute(0, 2, 1).contiguous()

        outputs = torch.cat((input_left, x_right), dim=-1)
        outputs = channel_shuffle(outputs, groups=2)

        return outputs + inputs

class SSLayer(nn.Module):
    def __init__(
            self,
            dim,
            depth,
            attn_drop=0.,
            drop_path=0.,
            norm_layer=nn.LayerNorm,
            downsample=None,
            use_checkpoint=False,
            d_state=16,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint

        self.blocks = nn.ModuleList([
            Conv_SSM(
                hidden_dim=dim,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                norm_layer=norm_layer,
                attn_drop_rate=attn_drop,
                d_state=d_state,
            )
            for i in range(depth)])
        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):

        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class Mamba_PPG(nn.Module):
    def __init__(self, patch_size=4, in_chans=3, num_classes=1000, depths=[2, 4, 4, 2],
                 dims=[96, 192, 384, 768], d_state=16,
                 attn_drop_rate=0.2, drop_path_rate=0.0,
                 norm_layer=nn.LayerNorm,
                 use_checkpoint=False):
        super().__init__()
        self.num_classes = num_classes
        self.num_layers = len(depths)
        if isinstance(dims, int):
            dims = [int(dims * 2 ** i_layer) for i_layer in range(self.num_layers)]
        self.embed_dim = dims[0]
        self.num_features = dims[-1]
        self.dims = dims
        self.patch_embed = PatchEmbed1D(
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=self.embed_dim,
        )

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.layers = nn.ModuleList()

        for i_layer in range(self.num_layers):
            layer = SSLayer(
                dim=dims[i_layer],
                depth=depths[i_layer],
                d_state=math.ceil(dims[0] / 6) if d_state is None else d_state,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging1D if (i_layer < self.num_layers - 1) else None,
                use_checkpoint=use_checkpoint,
            )
            self.layers.append(layer)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.causal_time = CoordAtt(dims[-1], dims[-1])
        self.dropout = nn.Dropout(0.5)

        self.head = nn.Linear(self.num_features , num_classes) if num_classes > 0 else nn.Identity()
        self.apply(self._init_weights)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def _init_weights(self, m: nn.Module):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {'relative_position_bias_table'}

    def forward_backbone(self, x):
        inter_feat = []
        x = self.patch_embed(x)
        for layer in self.layers:
            x = layer(x)
            inter_feat.append(x)
        return x, inter_feat

    def forward(self, time_x):
        time_x, inter_feat = self.forward_backbone(time_x)

        time_x = time_x.permute(0, 2, 1)
        batch_size, channels, sequence_length = time_x.shape
        if sequence_length % 2:
            time_x = F.pad(time_x, (0, 1))
            sequence_length += 1
        time_x = time_x.reshape(batch_size, channels, sequence_length // 2, 2)
        time_att = self.causal_time(time_x)


        inv_time = (time_att * time_x).reshape(
            batch_size, channels, sequence_length
        )
        spe_time = ((1 - time_att) * time_x).reshape(
            batch_size, channels, sequence_length
        )

        inv_x = self.avgpool(inv_time)
        spe_x = self.avgpool(spe_time)

        x = torch.flatten(inv_x, start_dim=1)
        x = self.dropout(x)
        x = self.head(x)

        return x, inv_x, spe_x, inter_feat
