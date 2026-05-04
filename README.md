Stable-Diffusion-like модель, реализованная на основе предобученного VAE из Stable Diffusion и рукописной латентной диффузионной DDPM-модели.

Изображения кодируются VAE в латентное пространство, где U-Net обучается предсказывать добавленный гауссовский шум на разных шагах диффузии. В качестве базового диффузионного процесса реализован DDPM, а для ускоренного детерминированного семплирования добавлена поддержка DDIM.

Модель ориентирована на задачу super-resolution: на вход denoising U-Net подаётся зашумленный target latent и condition latent, полученный из low-resolution изображения.

- `diffusion.py` - diffusion model with DDPM and DDIM implementation
- `models.py` - UNet with time-embeddings and conditional-embeddings iplementation
- `vae.py` - latents decoding and encoding via VAE from pretrained model.
