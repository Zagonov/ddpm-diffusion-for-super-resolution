from __future__ import annotations

import torch


def load_vae(
    model_id: str = "CompVis/stable-diffusion-v1-4",
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
):
    from diffusers import AutoencoderKL

    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype)
    return vae.to(torch.device(device)).eval()


@torch.inference_mode()
def encode_latents(vae: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    device = next(vae.parameters()).device
    dtype = next(vae.parameters()).dtype
    posterior = vae.encode(images.to(device=device, dtype=dtype)).latent_dist
    return posterior.mean * vae.config.scaling_factor


@torch.inference_mode()
def decode_latents(vae: torch.nn.Module, latents: torch.Tensor) -> torch.Tensor:
    device = next(vae.parameters()).device
    dtype = next(vae.parameters()).dtype
    latents = latents.to(device=device, dtype=dtype) / vae.config.scaling_factor
    images = vae.decode(latents).sample
    return (images / 2 + 0.5).clamp(0, 1).float()
