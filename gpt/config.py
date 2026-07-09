"""Model size presets, in the spirit of the GPT-2 paper's four model sizes
(small/medium/large/xl), but scaled way down since this is trained
character-level on Tiny Shakespeare (~1MB) on CPU/single-GPU hardware,
not a web-scale corpus on a supercomputing cluster.
"""

from gpt.model import GPTConfig

# ~0.2M non-embedding params — sanity-check / CI / fast iteration
PICO = dict(n_layer=2, n_head=2, n_embd=64, block_size=64, dropout=0.0)

# ~0.8M non-embedding params — quick training runs on CPU
NANO = dict(n_layer=4, n_head=4, n_embd=128, block_size=128, dropout=0.1)

# ~10.7M non-embedding params — the default for this repo, trains in
# minutes on a single GPU and produces coherent Shakespeare-flavored text
SMALL = dict(n_layer=6, n_head=6, n_embd=384, block_size=256, dropout=0.1)

# ~29M non-embedding params — closer to nanoGPT's char-shakespeare config,
# needs a GPU to train in a reasonable time
MEDIUM = dict(n_layer=8, n_head=8, n_embd=512, block_size=512, dropout=0.1)

PRESETS = {
    "pico": PICO,
    "nano": NANO,
    "small": SMALL,
    "medium": MEDIUM,
}


def get_config(preset: str, vocab_size: int) -> GPTConfig:
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {list(PRESETS)}.")
    return GPTConfig(vocab_size=vocab_size, **PRESETS[preset])
