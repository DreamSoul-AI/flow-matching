"""
Pure-PyTorch, zero-dependency (no timm / diffusers / numpy) loader for:
  1. Official NYU SiT-XL/2 (ImageNet 256x256 Flow Matching, Linear path t: 0=noise -> 1=data)
  2. Official StabilityAI SD-VAE-ft-EMA Decoder (32x32x4 latent -> 256x256x3 RGB)

Both loaded with strict=True from `.shared/models/modelscope/` (downloaded via ModelScope).
"""

import math
from pathlib import Path

from PIL import Image
from safetensors.torch import load_file
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. Official NYU SiT-XL/2 Architecture (exact key-match to SiT-XL-2-256.pt)
# ==============================================================================
def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class PatchEmbed(nn.Module):
    def __init__(self, img_size: int = 32, patch_size: int = 2, in_chans: int = 4, embed_dim: int = 1152):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)  # (B, N, D)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size).to(self.mlp[0].weight.dtype)
        return self.mlp(t_freq)


class LabelEmbedder(nn.Module):
    def __init__(self, num_classes: int = 1000, hidden_size: int = 1152):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)
        self.num_classes = num_classes

    def forward(self, labels: torch.Tensor) -> torch.Tensor:
        return self.embedding_table(labels)


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16, qkv_bias: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.fc2 = nn.Linear(hidden_features, in_features, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class SiTBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(hidden_size, int(hidden_size * mlp_ratio))
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class SiT(nn.Module):
    def __init__(
        self,
        input_size: int = 32,
        patch_size: int = 2,
        in_channels: int = 4,
        hidden_size: int = 1152,
        depth: int = 28,
        num_heads: int = 16,
        mlp_ratio: float = 4.0,
        num_classes: int = 1000,
        learn_sigma: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.x_embedder.num_patches, hidden_size), requires_grad=False)
        self.blocks = nn.ModuleList([SiTBlock(hidden_size, num_heads, mlp_ratio) for _ in range(depth)])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        c = self.out_channels
        p = self.patch_size
        h = w = int(x.shape[1] ** 0.5)
        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], c, h * p, w * p)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = self.x_embedder(x) + self.pos_embed
        c = self.t_embedder(t) + self.y_embedder(y)
        for block in self.blocks:
            x = block(x, c)
        x = self.final_layer(x, c)
        out = self.unpatchify(x)
        # First 4 channels are velocity v; last 4 channels are learned sigma (unused in ODE)
        return out[:, :self.in_channels]

    def forward_with_cfg(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor, cfg_scale: float) -> torch.Tensor:
        """Standard SiT Classifier-Free Guidance on velocity v (1 batched forward pass)."""
        if cfg_scale == 1.0:
            return self.forward(x, t, y)
        y_null = torch.full_like(y, 1000)
        x_in = torch.cat([x, x], dim=0)
        t_in = torch.cat([t, t], dim=0)
        y_in = torch.cat([y, y_null], dim=0)
        v_all = self.forward(x_in, t_in, y_in)
        v_cond, v_uncond = v_all.chunk(2, dim=0)
        return v_uncond + cfg_scale * (v_cond - v_uncond)


def load_sit_xl_2(ckpt_path: str | Path, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> SiT:
    model = SiT(
        input_size=32, patch_size=2, in_channels=4, hidden_size=1152,
        depth=28, num_heads=16, mlp_ratio=4.0, num_classes=1000, learn_sigma=True,
    )
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if "ema" in sd:
        sd = sd["ema"]
    model.load_state_dict(sd, strict=True)
    return model.to(device=device, dtype=dtype).eval()


# ==============================================================================
# 2. Official SD-VAE-ft-EMA Decoder (exact key-match to diffusion_pytorch_model.safetensors)
# ==============================================================================
class VAEResnetBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch, eps=1e-6)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, out_ch, eps=1e-6)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x)
        return x + h


class VAEAttention(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.group_norm = nn.GroupNorm(32, ch, eps=1e-6)
        self.query = nn.Linear(ch, ch)
        self.key = nn.Linear(ch, ch)
        self.value = nn.Linear(ch, ch)
        self.proj_attn = nn.Linear(ch, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.group_norm(x).view(B, C, H * W).transpose(1, 2)
        q = self.query(h).unsqueeze(1)
        k = self.key(h).unsqueeze(1)
        v = self.value(h).unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v).squeeze(1)
        out = self.proj_attn(out).transpose(1, 2).view(B, C, H, W)
        return x + out


class VAEUpsample(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        return self.conv(x)


class VAEUpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, add_upsample: bool):
        super().__init__()
        self.resnets = nn.ModuleList([
            VAEResnetBlock(in_ch, out_ch),
            VAEResnetBlock(out_ch, out_ch),
            VAEResnetBlock(out_ch, out_ch),
        ])
        self.upsamplers = nn.ModuleList([VAEUpsample(out_ch)]) if add_upsample else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for res in self.resnets:
            x = res(x)
        if self.upsamplers is not None:
            for up in self.upsamplers:
                x = up(x)
        return x


class VAEMidBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.resnets = nn.ModuleList([VAEResnetBlock(ch, ch), VAEResnetBlock(ch, ch)])
        self.attentions = nn.ModuleList([VAEAttention(ch)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.resnets[0](x)
        x = self.attentions[0](x)
        x = self.resnets[1](x)
        return x


class VAEDecoderCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(4, 512, 3, padding=1)
        self.mid_block = VAEMidBlock(512)
        self.up_blocks = nn.ModuleList([
            VAEUpBlock(512, 512, add_upsample=True),
            VAEUpBlock(512, 512, add_upsample=True),
            VAEUpBlock(512, 256, add_upsample=True),
            VAEUpBlock(256, 128, add_upsample=False),
        ])
        self.conv_norm_out = nn.GroupNorm(32, 128, eps=1e-6)
        self.conv_out = nn.Conv2d(128, 3, 3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(z)
        h = self.mid_block(h)
        for up in self.up_blocks:
            h = up(h)
        return self.conv_out(F.silu(self.conv_norm_out(h)))


class SDVAEDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.post_quant_conv = nn.Conv2d(4, 4, 1)
        self.decoder = VAEDecoderCore()
        self.scaling_factor = 0.18215

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, batch_size: int = 16) -> torch.Tensor:
        """latents: (N, 4, 32, 32) -> RGB images (N, 3, 256, 256) in [-1, 1] float32."""
        outs = []
        dtype = self.post_quant_conv.weight.dtype
        for i in range(0, latents.shape[0], batch_size):
            z = (latents[i:i + batch_size] / self.scaling_factor).to(dtype)
            img = self.decoder(self.post_quant_conv(z)).float().clamp(-1.0, 1.0)
            outs.append(img)
        return torch.cat(outs, dim=0)


def load_sd_vae_decoder(safetensors_path: str | Path, device: torch.device, dtype: torch.dtype = torch.float16) -> SDVAEDecoder:
    vae = SDVAEDecoder()
    full_sd = load_file(str(safetensors_path))
    dec_sd = {k: v for k, v in full_sd.items() if k.startswith("decoder.") or k.startswith("post_quant_conv.")}
    vae.load_state_dict(dec_sd, strict=True)
    return vae.to(device=device, dtype=dtype).eval()


def save_image_grid_256(imgs_m1_1: torch.Tensor, path: str | Path, nrow: int = 2, pad: int = 4) -> None:
    """Pure PIL grid saver (zero NumPy dependency)."""
    imgs = ((imgs_m1_1.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8)
    n, _, H, W = imgs.shape
    ncol = math.ceil(n / nrow)
    canvas = Image.new("RGB", (nrow * W + (nrow + 1) * pad, ncol * H + (ncol + 1) * pad), (18, 18, 22))
    for i in range(n):
        r, c = divmod(i, nrow)
        raw = bytes(imgs[i].permute(1, 2, 0).contiguous().view(-1).tolist())
        tile = Image.frombytes("RGB", (W, H), raw)
        canvas.paste(tile, (pad + c * (W + pad), pad + r * (H + pad)))
    canvas.save(str(path))


@torch.no_grad()
def sanity_check():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    repo_root = Path(__file__).resolve().parents[2]
    sit_path = repo_root / ".shared/models/modelscope/SiT-XL-2-256/SiT-XL-2-256.pt"
    vae_path = repo_root / ".shared/models/modelscope/sd-vae-ft-ema/diffusion_pytorch_model.safetensors"
    out_dir = repo_root / ".tmp/sit_imagenet256"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading SiT-XL/2 (strict=True)...")
    sit = load_sit_xl_2(sit_path, device=device, dtype=torch.bfloat16)
    print("Loading SD-VAE-ft-EMA decoder (strict=True)...")
    vae = load_sd_vae_decoder(vae_path, device=device, dtype=torch.float16)

    # 4 classic ImageNet classes: Golden Retriever (207), Macaw (88), Giant Panda (388), Volcano (980)
    torch.manual_seed(42)
    y = torch.tensor([207, 88, 388, 980], device=device, dtype=torch.long)
    x = torch.randn(4, 4, 32, 32, device=device, dtype=torch.float32)

    # Standard NYU SiT Linear ODE: t = 0 (noise) -> t = 1 (data), 25 Euler steps, cfg = 4.0
    steps = 25
    ts = torch.linspace(0.0, 1.0, steps + 1, device=device)
    for k in range(steps):
        t_cur = ts[k].expand(4)
        dt = ts[k + 1] - ts[k]
        v = sit.forward_with_cfg(x.to(torch.bfloat16), t_cur, y, cfg_scale=4.0).float()
        x = x + dt * v

    imgs = vae.decode(x)
    out_png = out_dir / "sit_sanity_check.png"
    save_image_grid_256(imgs, out_png, nrow=2)
    print(f"Sanity check PASSED! Saved {out_png}")


if __name__ == "__main__":
    sanity_check()
