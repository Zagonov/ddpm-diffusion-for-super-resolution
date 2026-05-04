from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianDiffusion(nn.Module):
    """DDPM forward process with DDPM and DDIM reverse samplers."""

    def __init__(
        self,
        denoiser: nn.Module,
        sample_shape: tuple[int, ...],
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.sample_shape = sample_shape
        self.timesteps = timesteps

        device = torch.device(device)
        self.denoiser.to(device)

        betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        alphas_cumprod_with_initial_one = F.pad(alphas_cumprod, (1, 0), value=1.0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("alphas_cumprod_with_initial_one", alphas_cumprod_with_initial_one)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.rsqrt(alphas_cumprod))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1.0))

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_mean_coef1 = betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        posterior_mean_coef2 = (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)

        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer("posterior_log_variance_clipped", torch.log(posterior_variance.clamp(min=1e-20)))
        self.register_buffer("posterior_mean_coef1", posterior_mean_coef1)
        self.register_buffer("posterior_mean_coef2", posterior_mean_coef2)

    @property
    def device(self) -> torch.device:
        return self.betas.device

    @staticmethod
    def _broadcast_shape(x_shape: torch.Size | tuple[int, ...]) -> tuple[int, ...]:
        return (1,) * (len(x_shape) - 1)

    def extract(self, values: torch.Tensor, timesteps: torch.LongTensor, x_shape: torch.Size | tuple[int, ...]) -> torch.Tensor:
        return values[timesteps].reshape(-1, *self._broadcast_shape(x_shape))

    def predict_noise(self, x_t: torch.Tensor, t: torch.LongTensor, condition: torch.Tensor) -> torch.Tensor:
        return self.denoiser(x_t, t, condition.to(self.device))

    def q_sample(self, x_0: torch.Tensor, t: torch.LongTensor, noise: torch.Tensor) -> torch.Tensor:
        return (
            self.extract(self.sqrt_alphas_cumprod, t, x_0.shape) * x_0
            + self.extract(self.sqrt_one_minus_alphas_cumprod, t, x_0.shape) * noise
        )

    def predict_x0_from_noise(self, x_t: torch.Tensor, t: torch.LongTensor, noise: torch.Tensor) -> torch.Tensor:
        return (
            self.extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - self.extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * noise
        )

    def q_posterior(
        self,
        x_0: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.LongTensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = (
            self.extract(self.posterior_mean_coef1, t, x_t.shape) * x_0
            + self.extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        variance = self.extract(self.posterior_variance, t, x_t.shape)
        log_variance = self.extract(self.posterior_log_variance_clipped, t, x_t.shape)
        return mean, variance, log_variance

    def p_mean_variance(
        self,
        x_t: torch.Tensor,
        t: torch.LongTensor,
        condition: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        noise_pred = self.predict_noise(x_t, t, condition)
        x_0_pred = self.predict_x0_from_noise(x_t, t, noise_pred)
        mean, variance, log_variance = self.q_posterior(x_0_pred, x_t, t)
        return mean, variance, log_variance, x_0_pred

    def ddpm_loss(self, x_0: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        x_0 = x_0.to(self.device)
        condition = condition.to(self.device)
        batch_size = x_0.shape[0]
        t = torch.randint(0, self.timesteps, (batch_size,), device=self.device, dtype=torch.long)
        noise = torch.randn_like(x_0)
        x_t = self.q_sample(x_0, t, noise)
        noise_pred = self.predict_noise(x_t, t, condition)
        return F.mse_loss(noise_pred, noise)

    @torch.no_grad()
    def ddpm_step(self, x_t: torch.Tensor, t: torch.LongTensor, condition: torch.Tensor) -> torch.Tensor:
        mean, _, log_variance, _ = self.p_mean_variance(x_t, t, condition)
        noise = torch.randn_like(x_t)
        nonzero_mask = (t != 0).float().reshape(-1, *self._broadcast_shape(x_t.shape))
        return mean + nonzero_mask * torch.exp(0.5 * log_variance) * noise

    @torch.no_grad()
    def sample_ddpm(self, batch_size: int, condition: torch.Tensor) -> torch.Tensor:
        self.denoiser.eval()
        condition = condition.to(self.device)
        x_t = torch.randn((batch_size, *self.sample_shape), device=self.device)

        for timestep in range(self.timesteps - 1, -1, -1):
            t = torch.full((batch_size,), timestep, device=self.device, dtype=torch.long)
            x_t = self.ddpm_step(x_t, t, condition)
        return x_t

    @torch.no_grad()
    def ddim_step(
        self,
        x_t: torch.Tensor,
        t: torch.LongTensor,
        t_prev: torch.LongTensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        noise_pred = self.predict_noise(x_t, t, condition)
        alpha_t = self.extract(self.alphas_cumprod, t, x_t.shape)
        alpha_prev = self.extract(self.alphas_cumprod_with_initial_one, t_prev + 1, x_t.shape)
        x_0_pred = (x_t - torch.sqrt(1.0 - alpha_t) * noise_pred) / torch.sqrt(alpha_t)
        return torch.sqrt(alpha_prev) * x_0_pred + torch.sqrt(1.0 - alpha_prev) * noise_pred

    @torch.no_grad()
    def sample_ddim(self, batch_size: int, condition: torch.Tensor, num_steps: int = 50) -> torch.Tensor:
        self.denoiser.eval()
        condition = condition.to(self.device)
        x_t = torch.randn((batch_size, *self.sample_shape), device=self.device)

        timesteps = torch.linspace(self.timesteps - 1, 0, num_steps, device=self.device).long()
        prev_timesteps = torch.cat([timesteps[1:], torch.tensor([-1], device=self.device, dtype=torch.long)])

        for timestep, prev_timestep in zip(timesteps, prev_timesteps):
            t = torch.full((batch_size,), int(timestep.item()), device=self.device, dtype=torch.long)
            t_prev = torch.full((batch_size,), int(prev_timestep.item()), device=self.device, dtype=torch.long)
            x_t = self.ddim_step(x_t, t, t_prev, condition)
        return x_t
