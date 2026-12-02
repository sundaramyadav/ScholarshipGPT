"""
Step 3 - Decoder-only Transformer, written out explicitly to match the lecture notation.

  x_i = sqrt(d_model) e(t_i) + p_i           token embedding + sinusoidal positional encoding
  q_i = W_Q x_i, k_i = W_K x_i, v_i = W_V x_i  (per head h; implemented as one fused matrix per role)
  S   = Q K^T / sqrt(d_k)                     scaled match scores
  S_ij = -inf for j > i                       causal mask (no peeking at future tokens)
  A   = softmax_row(S),  Z = A V              attention weights and weighted sum of values
  MultiHead(X) = Concat(head_1..head_H) W_O
  Block: x = x + MHA(LN(x));  x = x + FFN(LN(x))   (pre-norm residual block, as in GPT-2)
  LM head: logits = LN(x) W_out, one logit per vocabulary token
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 768
    block_size: int = 256      # context length T
    n_layer: int = 4           # decoder blocks
    n_head: int = 6            # attention heads
    d_model: int = 192         # embedding / residual width
    d_ff: int = 768            # feed-forward hidden width (4 x d_model)
    dropout: float = 0.1
    tie_weights: bool = True   # share E and W_out

    def to_dict(self):
        return asdict(self)


def sinusoidal_positions(block_size, d_model):
    """PE(pos,2i)=sin(pos*w_i), PE(pos,2i+1)=cos(pos*w_i), w_i = 1/10000^(2i/d_model).  No parameters."""
    pos = torch.arange(block_size).unsqueeze(1).float()
    i = torch.arange(0, d_model, 2).float()
    w = 1.0 / (10000 ** (i / d_model))
    pe = torch.zeros(block_size, d_model)
    pe[:, 0::2] = torch.sin(pos * w)
    pe[:, 1::2] = torch.cos(pos * w)
    return pe


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0, "d_model must split evenly across heads"
        self.h = cfg.n_head
        self.d_k = cfg.d_model // cfg.n_head
        # W_Q, W_K, W_V for all heads at once: column block h of W_Q is W_Q^(h) (d_model x d_k)
        self.W_Q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_K = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_V = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_O = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)

    def forward(self, x, return_attn=False):
        B, T, D = x.shape
        # 1. Project, then split the last dim into H heads of size d_k: (B, H, T, d_k)
        q = self.W_Q(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        k = self.W_K(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        v = self.W_V(x).view(B, T, self.h, self.d_k).transpose(1, 2)
        # 2. Scores S = Q K^T / sqrt(d_k): (B, H, T, T)
        s = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)
        # 3. Causal mask: position i may only attend to j <= i
        s = s.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
        # 4. Row-wise softmax over source positions j
        a = F.softmax(s, dim=-1)
        a = self.attn_drop(a)
        # 5. Weighted sum of values, then concatenate heads and mix with W_O
        z = (a @ v).transpose(1, 2).contiguous().view(B, T, D)
        y = self.resid_drop(self.W_O(z))
        return (y, a) if return_attn else y


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class DecoderBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # residual connection around attention
        x = x + self.ffn(self.ln2(x))    # residual connection around the FFN
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)                # E: |V| x d_model
        self.register_buffer("pos_enc", sinusoidal_positions(cfg.block_size, cfg.d_model), persistent=False)
        self.emb_scale = math.sqrt(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)      # W_out: d_model x |V|
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init)
        for n, p in self.named_parameters():       # GPT-2: scale residual output projections
            if n.endswith("W_O.weight") or n.endswith("fc2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, loss_mask=None):
        B, T = idx.shape
        assert T <= self.cfg.block_size
        # Token embeddings are initialised with std 0.02 while sinusoidal PE values lie in [-1, 1].
        # Without rescaling, position would drown out token identity, so (as in Vaswani et al. 2017)
        # the embedding is multiplied by sqrt(d_model) before the positional vector is added.
        x = self.drop(self.tok_emb(idx) * self.emb_scale + self.pos_enc[:T])
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))                    # (B, T, |V|)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), reduction="none")
        if loss_mask is not None:                              # SFT: only score answer tokens
            m = loss_mask.view(-1).float()
            loss = (loss * m).sum() / m.sum().clamp(min=1)
        else:
            loss = loss.mean()
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, stop_id=None):
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.block_size:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :]
            if temperature == 0:
                nxt = logits.argmax(-1, keepdim=True)          # greedy
            else:
                logits = logits / temperature
                if top_k:
                    v, _ = torch.topk(logits, top_k)
                    logits[logits < v[:, [-1]]] = -float("inf")
                nxt = torch.multinomial(F.softmax(logits, -1), 1)
            idx = torch.cat([idx, nxt], 1)
            if stop_id is not None and nxt.item() == stop_id:
                break
        return idx
