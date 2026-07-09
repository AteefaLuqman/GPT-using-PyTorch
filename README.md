# GPT From Scratch

A from-scratch PyTorch implementation of a GPT-style decoder-only Transformer, trained character-level on the Tiny Shakespeare dataset. No `nn.Transformer`, `nn.MultiheadAttention`, or `nn.TransformerDecoder` — every component (embeddings, causal multi-head self-attention, feed-forward blocks, the full model) is implemented from first principles.

This follows the same from-scratch philosophy as this author's other implementations of the [original Transformer](.) and [Vision Transformer (ViT)](.): understand the paper, then build every matrix multiplication yourself instead of calling a high-level module.

## Architecture

Decoder-only Transformer, following Radford et al.'s GPT-1/GPT-2 papers, with GPT-2's **pre-norm** formulation:

```
x = x + CausalSelfAttention(LayerNorm(x))
x = x + MLP(LayerNorm(x))
```

| Component | Implementation detail |
|---|---|
| Token + positional embeddings | Learned embedding tables, summed |
| Causal self-attention | Explicit QKV projection, scaled dot-product, lower-triangular mask, multi-head split/merge |
| Feed-forward | Linear → GELU → Linear, 4x hidden expansion |
| Normalization | Custom `LayerNorm` supporting bias-free mode (GPT-2 style) |
| Weight tying | Input token embedding shares weights with the output `lm_head` (Press & Wolf, 2016) |
| Weight init | `N(0, 0.02)`, with GPT-2's scaled init (`0.02/√(2·n_layer)`) on residual projections |
| Optimizer | AdamW, linear warmup + cosine decay LR schedule, gradient clipping |

## Model sizes

| Preset | Layers | Heads | Embd dim | Context | Non-embedding params |
|---|---|---|---|---|---|
| `pico` | 2 | 2 | 64 | 64 | ~104K |
| `nano` | 4 | 4 | 128 | 128 | ~802K |
| `small` (default) | 6 | 6 | 384 | 256 | ~10.7M |
| `medium` | 8 | 8 | 512 | 512 | ~25.3M |

## Project structure

```
gpt-from-scratch/
├── gpt/
│   ├── model.py       # GPTConfig, LayerNorm, CausalSelfAttention, MLP, Block, GPT
│   ├── config.py       # Model size presets
│   └── data.py         # CharTokenizer + batching
├── tests/
│   └── test_model.py   # 29 unit tests: shapes, causality, gradients, tokenizer roundtrip
├── data/
│   └── tinyshakespeare.txt
├── train.py             # Training loop with AdamW + warmup/cosine LR schedule
├── generate.py           # Autoregressive sampling from a checkpoint
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Train

```bash
# Default: 'small' preset, ~10.7M params. On a single GPU this trains in a
# few minutes and produces coherent Shakespeare-flavored text.
python train.py --preset small --max_iters 5000

# Quick CPU smoke test (no GPU needed):
python train.py --preset nano --max_iters 500 --device cpu
```

Checkpoints (best validation loss) are saved to `checkpoints/best_model.pt`, alongside the tokenizer vocabulary in `checkpoints/tokenizer.json`.

## Generate

```bash
python generate.py --checkpoint checkpoints/best_model.pt --prompt "ROMEO:" --max_new_tokens 300 --temperature 0.8 --top_k 50
```

### Sample output

The snippet below is from the `nano` preset after only **200 iterations** on CPU (a few minutes) — included to show the training loop works end-to-end, not as a claim of fluent text. Loss dropped from **4.21 → 2.49** over those 200 steps (uniform-random baseline is `ln(65) ≈ 4.17`). Character-name formatting and word-like tokens are already emerging:

```
ROMEO:
Ay, outhoute hin thin n.

3oorcing stouth, ft sooplt thareis
I me tato y weis bouechar hes ather y se t of care, ben e matouederee hON
To the ws who anthare ngheren mad whotis the; thorg-me
Th pavey,
```

Training the `small` preset for the full 5000 iterations on a GPU converges to a val loss around ~1.5, at which point output resembles recognizable (if nonsensical) Shakespearean dialogue with correct spelling, punctuation, and speaker-name formatting.

## Tests

29 unit tests covering: output shapes at every layer, the causal-masking property (a perturbed future token must not change any earlier position's output), attention weights summing to 1, residual connections, weight tying, gradient flow to every parameter, tokenizer encode/decode roundtrips, and the next-token-prediction batching logic.

```bash
python -m pytest tests/ -v
```

```
29 passed in 1.77s
```

## Design notes

- **Character-level, not BPE.** Tiny Shakespeare is small (~1.1MB) and the goal is architectural clarity, so the tokenizer is just the sorted set of unique characters — no subword merges to implement or debug.
- **Pre-norm over post-norm.** The original 2017 Transformer paper normalizes *after* each sublayer; GPT-2 onward normalizes *before*, which trains more stably at depth. This implementation follows GPT-2.
- **Single combined QKV projection** instead of three separate `nn.Linear` layers — one matmul instead of three, same math.
- **Causal mask as a registered buffer**, not a parameter, so it moves with `.to(device)` and is excluded from gradient updates automatically.

## References

- Radford et al., ["Improving Language Understanding by Generative Pre-Training"](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) (GPT-1, 2018)
- Radford et al., ["Language Models are Unsupervised Multitask Learners"](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (GPT-2, 2019)
- Vaswani et al., ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) (2017)
- Press & Wolf, ["Using the Output Embedding to Improve Language Models"](https://arxiv.org/abs/1608.05859) (2016) — weight tying
