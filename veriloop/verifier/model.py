# VeriLoop authorship header
# Authors: Willie Matombo, Tino Abel Tembo, Thelma Munyuki (joint)
# AI disclosure: this file was generated with an AI assistant (Claude, Anthropic) following our instructions.
# Human contribution: we required a trained model of our own, chose to keep it small enough for a CPU, asked for it to be improved after it settled only 2 of 70 real claims, and reviewed the long-page augmentation and hard negatives.
"""A small BERT-style transformer encoder for claim verification, trained from scratch.

4 layers, hidden size 256, 4 attention heads, feed-forward 1024, pre-layer normalization, GELU, dropout 0.1,
token + position + segment + match embeddings, and a two-layer classifier on the [CLS] position.
7,356,675 trainable parameters with a 16,000-token vocabulary.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class ModelConfig:
    vocab_size: int = 16000
    max_len: int = 128
    hidden: int = 256
    layers: int = 4
    heads: int = 4
    ff: int = 1024
    dropout: float = 0.1
    n_match: int = 5
    n_labels: int = 3

    def to_dict(self) -> dict:
        return asdict(self)


class PilotVerifierModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.tok = nn.Embedding(cfg.vocab_size, h, padding_idx=0)
        self.pos = nn.Embedding(cfg.max_len, h)
        self.seg = nn.Embedding(2, h)
        self.match = nn.Embedding(cfg.n_match, h)
        self.drop = nn.Dropout(cfg.dropout)
        layer = nn.TransformerEncoderLayer(h, cfg.heads, cfg.ff, cfg.dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, norm=nn.LayerNorm(h), enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(h, h), nn.Tanh(), nn.Dropout(cfg.dropout), nn.Linear(h, cfg.n_labels))
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, ids: torch.Tensor, seg: torch.Tensor, mask: torch.Tensor, match: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(ids.size(1), device=ids.device).unsqueeze(0)
        x = self.tok(ids) + self.pos(pos) + self.seg(seg) + self.match(match)
        x = self.encoder(self.drop(x), src_key_padding_mask=~mask)
        return self.head(x[:, 0])


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
