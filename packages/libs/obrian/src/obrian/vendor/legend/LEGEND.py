"""Reference PyTorch implementation of LEGEND.

LEGEND combines a channel-adaptive EEG encoder, Mamba2 sequence blocks,
signal-language alignment, and flow matching latent denoising.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from obrian.vendor.mamba2_torch.mamba2_simple import Mamba2Simple


class Attention(nn.Module):
    """Multi-head self-attention used for channel aggregation."""

    def __init__(self, dim: int, n_heads: int) -> None:
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        xq = xq.view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
        xk = xk.view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
        xv = xv.view(batch_size, -1, self.n_heads, self.head_dim).transpose(1, 2)
        output = F.scaled_dot_product_attention(xq, xk, xv).transpose(1, 2)
        return self.wo(output.flatten(-2))


class SignalEncoder(nn.Module):
    """Convert variable-channel EEG into a sequence of signal tokens."""

    def __init__(
        self,
        dim: int = 256,
        n_heads: int = 8,
        max_signal_tokens: int = 256,
        n_fft: int = 200,
    ) -> None:
        super().__init__()
        if dim % 32 != 0:
            raise ValueError("dim must be divisible by 32 for GroupNorm")
        self.n_fft = n_fft
        self.hop_length = n_fft // 4
        self.max_signal_tokens = max_signal_tokens
        self.register_buffer("hann_window", torch.hann_window(n_fft))
        self.conv_proj = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, stride=2),
            nn.ReLU(),
            nn.Conv2d(
                32,
                dim,
                kernel_size=(5, 1),
                stride=(5, 1),
                bias=False,
            ),
            nn.GroupNorm(num_groups=32, num_channels=dim),
            nn.GELU(),
        )
        self.channel_norm = nn.LayerNorm(dim)
        self.channel_attn = Attention(dim, n_heads=n_heads)
        self.position_embedding = nn.Parameter(
            torch.zeros(1, max_signal_tokens, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("EEG input must have shape [batch, channels, samples]")
        batch_size, channels, signal_length = x.shape

        x_mean = x.mean(dim=-1, keepdim=True)
        x_std = x.std(dim=-1, keepdim=True)
        x = (x - x_mean) / (x_std + 1e-6)

        padded_length = self.n_fft * math.ceil(signal_length / self.n_fft)
        if padded_length > signal_length:
            x = F.pad(x, (0, padded_length - signal_length))

        x = x.reshape(batch_size * channels, -1)
        x = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.hann_window,
            return_complex=True,
            normalized=True,
        )
        x = torch.log1p(x.abs()).unsqueeze(1)
        x = self.conv_proj(x)

        _, embedding_dim, height, width = x.shape
        x = rearrange(
            x,
            "(b c) d h w -> (b h w) c d",
            b=batch_size,
            c=channels,
        )
        x = x + self.channel_attn(self.channel_norm(x))
        x = x.mean(dim=1, keepdim=True)
        x = rearrange(
            x,
            "(b h w) 1 d -> b (h w) d",
            b=batch_size,
            h=height,
            w=width,
            d=embedding_dim,
        )
        if x.shape[1] > self.max_signal_tokens:
            raise ValueError(
                f"signal produces {x.shape[1]} tokens, exceeding "
                f"max_signal_tokens={self.max_signal_tokens}"
            )
        return x + self.position_embedding[:, : x.shape[1]]


class MambaBlock(nn.Module):
    """Residual Mamba2 block."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.mamba = Mamba2Simple(d_model=dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mamba(x)


class LEGEND(nn.Module):
    """Language-aligned EEG backbone with flow matching regularization."""

    def __init__(
        self,
        dim: int = 256,
        vocab_size: int = 151936,
        n_layers: int = 8,
        n_heads: int = 8,
        max_signal_tokens: int = 256,
    ) -> None:
        super().__init__()
        if (2 * dim) % 128 != 0:
            raise ValueError("2 * dim must be divisible by 128 for Mamba2Simple")
        self.dim = dim
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        # Keep the original public attribute names for checkpoint compatibility.
        self.Encoder = SignalEncoder(
            dim=dim,
            n_heads=n_heads,
            max_signal_tokens=max_signal_tokens,
        )
        self.embedding = nn.Embedding(vocab_size, dim)
        self.block = nn.ModuleList([MambaBlock(dim) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight
        self.fm_head = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.SiLU(),
            nn.Linear(4 * dim, dim),
        )

    @staticmethod
    def interpolate_flow(z1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample z_t and its target vector field v_t = z_1 - z_0."""

        batch_size = z1.shape[0]
        u = torch.rand(batch_size, 1, 1, device=z1.device, dtype=z1.dtype)
        t = torch.sigmoid(u)
        z0 = torch.randn_like(z1)
        zt = (1 - t) * z0 + t * z1
        return zt, z1 - z0

    def forward(
        self,
        x: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        use_fm_loss: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        signal_tokens = self.Encoder(x)
        target_velocity = None
        if use_fm_loss:
            signal_tokens, target_velocity = self.interpolate_flow(signal_tokens)

        text_tokens = None if input_ids is None else self.embedding(input_ids)
        tokens = (
            signal_tokens
            if text_tokens is None
            else torch.cat([signal_tokens, text_tokens], dim=1)
        )
        for block in self.block:
            tokens = block(tokens)
        tokens = self.norm(tokens)

        signal_length = signal_tokens.shape[1]
        output = (
            tokens
            if text_tokens is None
            else self.lm_head(tokens[:, signal_length:])
        )
        fm_loss = None
        if target_velocity is not None:
            predicted_velocity = self.fm_head(tokens[:, :signal_length])
            fm_loss = F.mse_loss(predicted_velocity, target_velocity.detach())
        return output, fm_loss


class LEGENDClassifier(nn.Module):
    """Mean-pooled classification head for downstream fine-tuning."""

    def __init__(
        self,
        dim: int = 256,
        vocab_size: int = 151936,
        n_layers: int = 8,
        num_classes: int = 5,
        n_heads: int = 8,
        max_signal_tokens: int = 256,
    ) -> None:
        super().__init__()
        self.backbone = LEGEND(
            dim=dim,
            vocab_size=vocab_size,
            n_layers=n_layers,
            n_heads=n_heads,
            max_signal_tokens=max_signal_tokens,
        )
        self.classification_head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        signal_features, _ = self.backbone(x)
        return self.classification_head(signal_features.mean(dim=1))


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("LEGEND's Mamba2 backbone requires a CUDA-capable GPU.")
    device = "cuda"
    model = LEGEND(dim=256, vocab_size=1024, n_layers=2).to(device)
    eeg = torch.randn(1, 4, 1000, device=device)
    input_ids = torch.randint(0, 1024, (1, 16), device=device)
    logits, flow_loss = model(eeg, input_ids, use_fm_loss=True)
    print("logits:", tuple(logits.shape), "flow loss:", flow_loss.item())
