"""A tiny GPT: a Pre-LayerNorm causal Transformer language model (about 17M parameters by default)."""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 8000  # always replaced by the trained tokenizer's real size
    block_size: int = 512   # context length: the most tokens the model can look at
    n_layer: int = 8        # number of Transformer blocks
    n_head: int = 6         # attention heads per block (d_model must divide evenly)
    d_model: int = 384      # width of the embeddings and of the residual stream
    dropout: float = 0.2    # dropout on embeddings, attention weights and residual branches


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_head == 0, "d_model must be divisible by n_head"
        self.n_head = cfg.n_head
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)  # queries, keys and values in one matmul
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)     # writes the result into the residual stream
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim): every head attends on its own
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        # The call above computes exactly this, but faster and without storing the T x T matrix:
        #   att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))      # (B, nh, T, T) scores
        #   causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        #   att = att.masked_fill(~causal, float("-inf"))                # no looking at later tokens
        #   att = F.softmax(att, dim=-1)                                 # each row sums to 1
        #   att = F.dropout(att, p=self.dropout, training=self.training)
        #   y = att @ v                                                  # (B, nh, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # put the heads side by side again
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.gelu = nn.GELU()
        self.proj = nn.Linear(4 * cfg.d_model, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(self.gelu(self.fc(x))))


class Block(nn.Module):
    """Pre-LN block: normalize the input of each branch, then add the branch output to the residual."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))  # tokens exchange information
        x = x + self.mlp(self.ln2(x))   # each token is processed on its own
        return x


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)  # learned position embeddings
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tied: one matrix embeds tokens and scores them

        # GPT-2 initialization: small normal weights and zero biases ...
        self.apply(self._init_weights)
        # ... and the two projections that write into the residual stream start 1/sqrt(2 * n_layer)
        # smaller, so the residual stream doesn't grow with depth.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        # nn.LayerNorm already starts with weight 1 and bias 0

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())  # the tied matrix is counted once
        if non_embedding:
            n -= self.tok_emb.weight.numel() + self.pos_emb.weight.numel()
        return n

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        """idx: (B, T) token ids. targets: (B, T) next-token ids, -100 = ignore. Returns (logits, loss)."""
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"{T} tokens is more than block_size={self.cfg.block_size}")
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))  # (B, T, vocab_size)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=0, top_p=1.0,
                 repetition_penalty=1.0, stop_ids=()):
        """Sample up to max_new_tokens after the prompt idx (shape (1, T)), yielding one token id at a time.

        temperature: 0 = always take the most likely token; higher = more random.
        top_k: sample only from the k most likely tokens (0 = off).
        top_p: sample only from the smallest set of tokens whose probabilities add up to top_p (1.0 = off).
        repetition_penalty: >1 makes tokens already generated in this call less likely (1.0 = off).
        stop_ids: stop, without yielding it, as soon as one of these tokens is sampled.
        Call model.eval() first so dropout is off.
        """
        assert idx.size(0) == 1, "generate() handles one sequence at a time"
        generated = []
        for _ in range(max_new_tokens):
            context = idx[:, -self.cfg.block_size:]  # crop to the context window
            logits, _ = self(context)
            logits = logits[0, -1].float()  # scores for the next token, shape (vocab_size,)
            if repetition_penalty != 1.0 and generated:
                seen = torch.tensor(sorted(set(generated)), device=logits.device)
                scores = logits[seen]
                logits[seen] = torch.where(scores > 0, scores / repetition_penalty, scores * repetition_penalty)
            if temperature <= 0:
                next_id = int(logits.argmax())
            else:
                logits = logits / temperature
                if top_k > 0:
                    kth_best = torch.topk(logits, min(top_k, logits.numel())).values[-1]
                    logits[logits < kth_best] = float("-inf")
                if top_p < 1.0:
                    sorted_logits, order = torch.sort(logits, descending=True)
                    probs = F.softmax(sorted_logits, dim=-1)
                    # drop a token when the tokens ranked above it already reach top_p
                    sorted_logits[probs.cumsum(-1) - probs > top_p] = float("-inf")
                    logits = torch.full_like(logits, float("-inf")).scatter(0, order, sorted_logits)
                next_id = int(torch.multinomial(F.softmax(logits, dim=-1), 1))
            if next_id in stop_ids:
                return
            generated.append(next_id)
            idx = torch.cat([idx, idx.new_tensor([[next_id]])], dim=1)
            yield next_id
