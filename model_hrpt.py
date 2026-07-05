import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

N_LAYERS = 20
D_MODEL = 1024
N_HEADS = 16
HEAD_DIM = 64
D_FF = 2730
SEQ_LEN = 2048
VOCAB_SIZE = 50304
CHUNK_SIZE = 16
MTP_WEIGHT = 0.3
ROPE_THETA = 10000.0


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (x.pow(2).mean(-1, keepdim=True) + self.eps).rsqrt() * self.weight


def build_rope(seq_len: int, head_dim: int, theta: float, device=None):
    pos = torch.arange(seq_len, device=device).float()
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.outer(pos, freqs)
    return torch.cos(t), torch.sin(t)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    T = x.size(2)
    x1, x2 = x[..., : x.size(-1) // 2], x[..., x.size(-1) // 2:]
    c = cos[:T].unsqueeze(0).unsqueeze(0)
    s = sin[:T].unsqueeze(0).unsqueeze(0)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class RecurrentMixer(nn.Module):
    def __init__(self, d: int, chunk_size: int = CHUNK_SIZE):
        super().__init__()
        self.chunk_size = chunk_size
        self.Wg = nn.Linear(d, d, bias=False)
        self.Wx = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        pad = (-T) % self.chunk_size
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        C = x.size(1) // self.chunk_size
        x = x.view(B, C, self.chunk_size, D)

        h = x.new_zeros(B, C, D)
        steps = []
        for t in range(self.chunk_size):
            xt = x[:, :, t]
            g = torch.sigmoid(self.Wg(xt))
            h = g * h + (1 - g) * self.Wx(xt)
            steps.append(h.unsqueeze(2))

        return torch.cat(steps, 2).view(B, -1, D)[:, :T]


class Attention(nn.Module):
    def __init__(self, d: int, n_heads: int, head_dim: int, seq_len: int):
        super().__init__()
        inner = n_heads * head_dim
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.Wq = nn.Linear(d, inner, bias=False)
        self.Wk = nn.Linear(d, inner, bias=False)
        self.Wv = nn.Linear(d, inner, bias=False)
        self.Wo = nn.Linear(inner, d, bias=False)
        cos, sin = build_rope(seq_len, head_dim, ROPE_THETA)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        H, Dh = self.n_heads, self.head_dim
        q = self.Wq(x).view(B, T, H, Dh).transpose(1, 2)
        k = self.Wk(x).view(B, T, H, Dh).transpose(1, 2)
        v = self.Wv(x).view(B, T, H, Dh).transpose(1, 2)
        q = q / (q.norm(dim=-1, keepdim=True) + 1e-6)
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
        q = apply_rope(q, self.cos, self.sin)
        k = apply_rope(k, self.cos, self.sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.Wo(out.transpose(1, 2).contiguous().view(B, T, H * Dh))


class MLP(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.W1 = nn.Linear(d, d_ff, bias=False)
        self.W2 = nn.Linear(d_ff, d, bias=False)
        self.W3 = nn.Linear(d, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W2(F.silu(self.W1(x)) * self.W3(x))


class HRPTBlock(nn.Module):
    def __init__(self, d: int, n_heads: int, head_dim: int, d_ff: int, seq_len: int, layer_id: int, n_layers: int):
        super().__init__()
        self.norm_r = RMSNorm(d)
        self.norm_a = RMSNorm(d)
        self.norm_m = RMSNorm(d)
        self.recurrent = RecurrentMixer(d)
        if torch.cuda.is_available():
            self.recurrent = torch.compile(self.recurrent, mode="reduce-overhead")
        self.attn = Attention(d, n_heads, head_dim, seq_len)
        self.mlp = MLP(d, d_ff)
        self.alpha = 1.0 - 0.3 * (layer_id / max(n_layers - 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.alpha * self.recurrent(self.norm_r(x))
        x = x + self.alpha * self.attn(self.norm_a(x))
        x = x + self.alpha * self.mlp(self.norm_m(x))
        return x


class HRPT(nn.Module):
    def __init__(
            self,
            vocab_size: int = VOCAB_SIZE,
            n_layers: int = N_LAYERS,
            d_model: int = D_MODEL,
            n_heads: int = N_HEADS,
            head_dim: int = HEAD_DIM,
            d_ff: int = D_FF,
            seq_len: int = SEQ_LEN,
            use_checkpointing: bool = True,
    ):
        super().__init__()
        self.use_checkpointing = use_checkpointing
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            HRPTBlock(d_model, n_heads, head_dim, d_ff, seq_len, i, n_layers)
            for i in range(n_layers)
        ])
        self.norm_out = RMSNorm(d_model)
        self._init_weights()

    def forward(self, x: torch.Tensor):
        h = self.embed(x)
        for blk in self.blocks:
            if self.use_checkpointing and self.training:
                h = checkpoint(blk, h, use_reentrant=False)
            else:
                h = blk(h)
        h = self.norm_out(h)
        logits1 = h @ self.embed.weight.T
        logits2 = h @ self.embed.weight.T
        return logits1, logits2

    def _init_weights(self):
        std = 0.02 / math.sqrt(2 * len(self.blocks))
        nn.init.normal_(self.embed.weight, 0.0, 0.02)
        for name, p in self.named_parameters():
            if "embed.weight" in name:
                continue
            if p.dim() >= 2:
                nn.init.normal_(p, 0.0, std)
            else:
                nn.init.zeros_(p)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
