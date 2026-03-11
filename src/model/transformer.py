"""GPT-style decoder-only transformer with configurable attention, position embeddings, and init."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) for better length extrapolation."""

    def __init__(self, dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len):
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def forward(self, seq_len):
        if seq_len > self.cos_cached.size(2):
            self._build_cache(seq_len)
        return self.cos_cached[:, :, :seq_len, :], self.sin_cached[:, :, :seq_len, :]


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def _apply_rotary(q, k, cos, sin):
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with Flash Attention, MQA, and RoPE support."""

    def __init__(self, d_model, n_head, block_size, dropout, bias,
                 use_flash=False, use_mqa=False, use_rope=False):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.use_flash = use_flash
        self.use_mqa = use_mqa
        self.use_rope = use_rope
        self.dropout_p = dropout

        if use_mqa:
            # Multi-Query: full Q, single shared K and V
            self.q_proj = nn.Linear(d_model, d_model, bias=bias)
            self.k_proj = nn.Linear(d_model, self.head_dim, bias=bias)
            self.v_proj = nn.Linear(d_model, self.head_dim, bias=bias)
        else:
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)

        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        if use_rope:
            self.rotary = RotaryEmbedding(self.head_dim, max_seq_len=block_size)

        if not use_flash:
            self.register_buffer(
                "mask",
                torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
            )

    def forward(self, x):
        B, T, C = x.size()

        if self.use_mqa:
            q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(B, T, 1, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(B, T, 1, self.head_dim).transpose(1, 2)
            k = k.expand(-1, self.n_head, -1, -1)
            v = v.expand(-1, self.n_head, -1, -1)
        else:
            q, k, v = self.qkv(x).split(C, dim=2)
            q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if self.use_rope:
            cos, sin = self.rotary(T)
            q, k = _apply_rotary(q, k, cos, sin)

        if self.use_flash:
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.dropout_p if self.training else 0.0,
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(y))


class FeedForward(nn.Module):
    """Position-wise feed-forward network with GELU activation."""

    def __init__(self, d_model: int, dropout: float, bias: bool):
        super().__init__()
        hidden = 4 * d_model
        self.fc1 = nn.Linear(d_model, hidden, bias=bias)
        self.fc2 = nn.Linear(hidden, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Single transformer block: attention + feed-forward with pre-norm residuals."""

    def __init__(self, d_model, n_head, block_size, dropout, bias,
                 use_flash=False, use_mqa=False, use_rope=False):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(
            d_model, n_head, block_size, dropout, bias,
            use_flash=use_flash, use_mqa=use_mqa, use_rope=use_rope,
        )
        self.ln2 = RMSNorm(d_model)
        self.ff = FeedForward(d_model, dropout, bias)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


class GPT(nn.Module):
    """GPT-style decoder-only language model."""

    def __init__(self, config):
        super().__init__()
        self.config = config

        use_flash = getattr(config, "attention_type", "standard") == "flash"
        use_mqa = getattr(config, "attention_type", "standard") == "mqa"
        use_rope = getattr(config, "pos_emb_type", "learned") == "rope"
        self.use_rope = use_rope
        self.use_grad_checkpoint = False  # set by trainer

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        if not use_rope:
            self.pos_emb = nn.Embedding(config.block_size, config.d_model)
        self.drop = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                config.d_model, config.n_head, config.block_size,
                config.dropout, config.bias,
                use_flash=use_flash, use_mqa=use_mqa, use_rope=use_rope,
            )
            for _ in range(config.n_layers)
        ])

        self.ln_f = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share embedding weights with output projection
        self.lm_head.weight = self.token_emb.weight

        # Label smoothing (set by trainer from TrainingConfig)
        self.label_smoothing = 0.0

        # Initialize weights
        init_type = getattr(config, "init_type", "gpt2")
        self.apply(self._init_weights)

        if init_type == "t_fixup":
            self._apply_t_fixup()
        else:
            # GPT-2 style: scale residual projections by 1/sqrt(2*n_layers)
            for name, p in self.named_parameters():
                if name.endswith("out_proj.weight") or name.endswith("fc2.weight"):
                    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layers))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _apply_t_fixup(self):
        """T-Fixup initialization: enables training without warmup.

        Scales embeddings by d^{-1/2}, attention V+output by (9N)^{-1/4},
        and FFN fc2 by (12N)^{-1/4} where N = n_layers.
        """
        n = self.config.n_layers
        d = self.config.d_model

        # Scale token embeddings
        self.token_emb.weight.data.mul_(d ** -0.5)
        if hasattr(self, "pos_emb"):
            self.pos_emb.weight.data.mul_(d ** -0.5)

        for block in self.blocks:
            # Scale attention V projection and output projection
            attn_scale = (9 * n) ** -0.25
            if hasattr(block.attn, "qkv"):
                # Scale V portion of QKV (last third)
                with torch.no_grad():
                    block.attn.qkv.weight.data[2 * d:].mul_(attn_scale)
            elif hasattr(block.attn, "v_proj"):
                block.attn.v_proj.weight.data.mul_(attn_scale)
            block.attn.out_proj.weight.data.mul_(attn_scale)

            # Scale FFN fc2
            ffn_scale = (12 * n) ** -0.25
            block.ff.fc2.weight.data.mul_(ffn_scale)

    def forward(self, idx, targets=None, loss_mask=None):
        B, T = idx.size()
        assert T <= self.config.block_size, f"Sequence length {T} exceeds block_size {self.config.block_size}"

        x = self.token_emb(idx)
        if not self.use_rope:
            pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
            x = x + self.pos_emb(pos)
        x = self.drop(x)

        for block in self.blocks:
            if self.use_grad_checkpoint and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            flat_logits = logits.view(-1, logits.size(-1))
            flat_targets = targets.view(-1)
            if loss_mask is not None:
                # Dynamic batching: only compute loss on non-padding tokens
                flat_mask = loss_mask.view(-1)
                loss = F.cross_entropy(
                    flat_logits[flat_mask], flat_targets[flat_mask],
                    label_smoothing=self.label_smoothing,
                )
            else:
                loss = F.cross_entropy(
                    flat_logits, flat_targets,
                    label_smoothing=self.label_smoothing,
                )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.7, top_k=50):
        """Autoregressive generation with temperature and top-k sampling."""
        for _ in range(max_new_tokens):
            # Crop to block_size if needed
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_next], dim=1)

        return idx

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
