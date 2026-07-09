"""Character-level tokenizer and batching for Tiny Shakespeare.

Character-level tokenization is deliberately simple (no BPE/subword merges)
so that the entire data pipeline can also be read and understood from
scratch. The vocabulary is just the sorted set of unique characters that
appear in the corpus.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class CharTokenizer:
    stoi: dict
    itos: dict

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        chars = sorted(set(text))
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for i, ch in enumerate(chars)}
        return cls(stoi=stoi, itos=itos)

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, text: str) -> list:
        return [self.stoi[ch] for ch in text]

    def decode(self, tokens) -> str:
        return "".join(self.itos[int(t)] for t in tokens)

    def save(self, path: str):
        Path(path).write_text(json.dumps({"stoi": self.stoi}))

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        stoi = json.loads(Path(path).read_text())["stoi"]
        itos = {int(i): ch for ch, i in stoi.items()}
        return cls(stoi=stoi, itos=itos)


def load_dataset(path: str, val_fraction: float = 0.1):
    """Load raw text, build a tokenizer, and split into train/val tensors."""
    text = Path(path).read_text()
    tokenizer = CharTokenizer.from_text(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    n = int(len(data) * (1 - val_fraction))
    train_data, val_data = data[:n], data[n:]
    return train_data, val_data, tokenizer


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str = "cpu"):
    """Sample a random batch of (input, target) sequences.

    For each sequence, target[i] is the next character after input[i] —
    i.e. targets are input shifted left by one position.
    """
    max_start = len(data) - block_size - 1
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)
