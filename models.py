from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, timesteps: torch.LongTensor) -> torch.Tensor:
        half_dim = self.dim // 2
        exponent = -math.log(10000.0) * torch.arange(half_dim, device=timesteps.device) / (half_dim - 1)
        frequencies = torch.exp(exponent)
        embeddings = timesteps.float()[:, None] * frequencies[None, :]
        return torch.cat([embeddings.sin(), embeddings.cos()], dim=-1)


class ResBlock(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, time_channels: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.time_proj = nn.Linear(time_channels, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_proj(time_emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class SelfAttentionBlock(nn.Module):

    def __init__(self, channels: int, num_heads: int = 4) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.attn = nn.MultiheadAttention(channels, num_heads=num_heads, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, height, width = x.shape
        h = self.norm(x).flatten(2).transpose(1, 2)
        h, _ = self.attn(h, h, h, need_weights=False)
        h = h.transpose(1, 2).reshape(batch_size, channels, height, width)
        return x + h


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_channels: int, attention: nn.Module) -> None:
        super().__init__()
        self.res1 = ResBlock(in_channels, out_channels, time_channels)
        self.res2 = ResBlock(out_channels, out_channels, time_channels)
        self.attn = attention
        self.downsample = nn.AvgPool2d(kernel_size=2)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.res1(x, time_emb)
        x = self.res2(x, time_emb)
        x = self.attn(x)
        return self.downsample(x), x


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, time_channels: int, attention: nn.Module) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.res1 = ResBlock(out_channels + skip_channels, out_channels, time_channels)
        self.res2 = ResBlock(out_channels, out_channels, time_channels)
        self.attn = attention

    def forward(self, x: torch.Tensor, skip: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        x = self.res1(x, time_emb)
        x = self.res2(x, time_emb)
        return self.attn(x)


class MidBlock(nn.Module):
    def __init__(self, channels: int, time_channels: int) -> None:
        super().__init__()
        self.res1 = ResBlock(channels, channels, time_channels)
        self.attn = SelfAttentionBlock(channels)
        self.res2 = ResBlock(channels, channels, time_channels)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        x = self.res1(x, time_emb)
        x = self.attn(x)
        return self.res2(x, time_emb)


class LatentUNet(nn.Module):

    def __init__(
        self,
        latent_channels: int = 4,
        condition_channels: int = 4,
        base_channels: int = 128,
        time_channels: int = 256,
    ) -> None:
        super().__init__()
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(time_channels),
            nn.Linear(time_channels, time_channels * 4),
            nn.SiLU(),
            nn.Linear(time_channels * 4, time_channels),
        )

        self.input = nn.Conv2d(latent_channels + condition_channels, base_channels, kernel_size=3, padding=1)

        self.down1 = DownBlock(base_channels, base_channels, time_channels, nn.Identity())
        self.down2 = DownBlock(base_channels, base_channels * 2, time_channels, nn.Identity())
        self.down3 = DownBlock(base_channels * 2, base_channels * 4, time_channels, SelfAttentionBlock(base_channels * 4))

        self.mid = MidBlock(base_channels * 4, time_channels)

        self.up1 = UpBlock(base_channels * 4, base_channels * 4, base_channels * 4, time_channels, SelfAttentionBlock(base_channels * 4))
        self.up2 = UpBlock(base_channels * 4, base_channels * 2, base_channels * 2, time_channels, nn.Identity())
        self.up3 = UpBlock(base_channels * 2, base_channels, base_channels, time_channels, nn.Identity())

        self.output = nn.Sequential(
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),
            nn.Conv2d(base_channels, latent_channels, kernel_size=1),
        )

    def forward(self, x_t: torch.Tensor, t: torch.LongTensor, condition: torch.Tensor) -> torch.Tensor:
        time_emb = self.time_embedding(t)
        x = self.input(torch.cat([x_t, condition], dim=1))

        x, skip1 = self.down1(x, time_emb)
        x, skip2 = self.down2(x, time_emb)
        x, skip3 = self.down3(x, time_emb)

        x = self.mid(x, time_emb)

        x = self.up1(x, skip3, time_emb)
        x = self.up2(x, skip2, time_emb)
        x = self.up3(x, skip1, time_emb)
        return self.output(x)


UNet = LatentUNet
