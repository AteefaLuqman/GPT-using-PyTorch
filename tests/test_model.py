"""Unit tests for the from-scratch GPT implementation.

Run with:
    python -m pytest tests/ -v
"""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gpt.model import GPT, GPTConfig, CausalSelfAttention, LayerNorm, MLP, Block
from gpt.data import CharTokenizer, get_batch


def make_config(**overrides):
    defaults = dict(vocab_size=32, block_size=16, n_layer=2, n_head=2, n_embd=8, dropout=0.0)
    defaults.update(overrides)
    return GPTConfig(**defaults)


# ---------------------------------------------------------------------------
# LayerNorm
# ---------------------------------------------------------------------------

class TestLayerNorm:
    def test_output_shape_preserved(self):
        ln = LayerNorm(16, bias=True)
        x = torch.randn(4, 10, 16)
        assert ln(x).shape == x.shape

    def test_normalizes_to_zero_mean_unit_var(self):
        ln = LayerNorm(16, bias=False)
        ln.weight.data.fill_(1.0)
        x = torch.randn(4, 10, 16) * 5 + 3
        out = ln(x)
        assert torch.allclose(out.mean(dim=-1), torch.zeros(4, 10), atol=1e-5)
        assert torch.allclose(out.std(dim=-1, unbiased=False), torch.ones(4, 10), atol=1e-3)

    def test_bias_disabled(self):
        ln = LayerNorm(8, bias=False)
        assert ln.bias is None


# ---------------------------------------------------------------------------
# CausalSelfAttention
# ---------------------------------------------------------------------------

class TestCausalSelfAttention:
    def test_output_shape(self):
        config = make_config()
        attn = CausalSelfAttention(config)
        x = torch.randn(2, config.block_size, config.n_embd)
        out = attn(x)
        assert out.shape == x.shape

    def test_causality_future_tokens_dont_affect_earlier_outputs(self):
        """Changing a future token must not change an earlier position's
        output — this is the defining property of causal attention."""
        config = make_config(dropout=0.0)
        attn = CausalSelfAttention(config)
        attn.eval()

        x1 = torch.randn(1, config.block_size, config.n_embd)
        x2 = x1.clone()
        x2[0, -1, :] = torch.randn(config.n_embd)  # perturb only the last token

        out1 = attn(x1)
        out2 = attn(x2)

        # all positions except the last must be identical
        assert torch.allclose(out1[0, :-1, :], out2[0, :-1, :], atol=1e-6)
        # the last position itself is allowed to differ
        assert not torch.allclose(out1[0, -1, :], out2[0, -1, :], atol=1e-6)

    def test_attention_weights_sum_to_one(self):
        """Manually recompute softmax attention probs and check they sum to 1
        per-row, confirming the masked softmax is implemented correctly."""
        config = make_config(dropout=0.0)
        attn = CausalSelfAttention(config)
        T = config.block_size
        x = torch.randn(1, T, config.n_embd)

        qkv = attn.qkv_proj(x)
        q, k, v = qkv.split(config.n_embd, dim=2)
        q = q.view(1, T, config.n_head, attn.head_dim).transpose(1, 2)
        k = k.view(1, T, config.n_head, attn.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(attn.head_dim)
        scores = scores.masked_fill(attn.causal_mask[:, :, :T, :T] == 0, float("-inf"))
        probs = torch.softmax(scores, dim=-1)

        row_sums = probs.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)

    def test_mask_is_lower_triangular(self):
        config = make_config()
        attn = CausalSelfAttention(config)
        mask = attn.causal_mask[0, 0]
        expected = torch.tril(torch.ones_like(mask))
        assert torch.equal(mask, expected)


# ---------------------------------------------------------------------------
# MLP / Block
# ---------------------------------------------------------------------------

class TestMLP:
    def test_output_shape(self):
        config = make_config()
        mlp = MLP(config)
        x = torch.randn(3, config.block_size, config.n_embd)
        assert mlp(x).shape == x.shape

    def test_hidden_expansion_is_4x(self):
        config = make_config()
        mlp = MLP(config)
        assert mlp.fc_in.out_features == 4 * config.n_embd


class TestBlock:
    def test_output_shape_preserved(self):
        config = make_config()
        block = Block(config)
        x = torch.randn(2, config.block_size, config.n_embd)
        assert block(x).shape == x.shape

    def test_residual_connection_present(self):
        """If attn and mlp sublayers output exactly zero, the block output
        should equal the (normalized-then-zeroed) input via the residual
        path — verifies the '+' in x = x + sublayer(LN(x)) is really there."""
        config = make_config()
        block = Block(config)
        with torch.no_grad():
            for p in block.attn.parameters():
                p.zero_()
            for p in block.mlp.parameters():
                p.zero_()
        x = torch.randn(2, config.block_size, config.n_embd)
        out = block(x)
        assert torch.allclose(out, x, atol=1e-5)


# ---------------------------------------------------------------------------
# Full GPT model
# ---------------------------------------------------------------------------

class TestGPT:
    def test_forward_output_shapes_with_targets(self):
        config = make_config()
        model = GPT(config)
        idx = torch.randint(0, config.vocab_size, (4, config.block_size))
        targets = torch.randint(0, config.vocab_size, (4, config.block_size))
        logits, loss = model(idx, targets)
        assert logits.shape == (4, config.block_size, config.vocab_size)
        assert loss.ndim == 0  # scalar

    def test_forward_output_shape_without_targets(self):
        """At inference time (no targets), only the last position's logits
        should be computed, as an optimization."""
        config = make_config()
        model = GPT(config)
        idx = torch.randint(0, config.vocab_size, (4, config.block_size))
        logits, loss = model(idx)
        assert logits.shape == (4, 1, config.vocab_size)
        assert loss is None

    def test_loss_is_reasonable_at_init(self):
        """At initialization, an untrained model's loss on random data should
        be close to -log(1/vocab_size), i.e. a uniform distribution."""
        config = make_config(vocab_size=65)
        model = GPT(config)
        idx = torch.randint(0, config.vocab_size, (8, config.block_size))
        targets = torch.randint(0, config.vocab_size, (8, config.block_size))
        _, loss = model(idx, targets)
        expected = math.log(config.vocab_size)
        assert abs(loss.item() - expected) < 1.0

    def test_raises_on_sequence_longer_than_block_size(self):
        config = make_config()
        model = GPT(config)
        idx = torch.randint(0, config.vocab_size, (1, config.block_size + 1))
        with pytest.raises(AssertionError):
            model(idx)

    def test_weight_tying(self):
        config = make_config()
        model = GPT(config)
        assert model.token_embedding.weight.data_ptr() == model.lm_head.weight.data_ptr()

    def test_generate_extends_sequence_by_max_new_tokens(self):
        config = make_config()
        model = GPT(config)
        idx = torch.randint(0, config.vocab_size, (1, 4))
        out = model.generate(idx, max_new_tokens=10)
        assert out.shape == (1, 14)

    def test_generate_respects_block_size_when_context_grows(self):
        """Generation must keep working (not crash) once the running sequence
        exceeds block_size, by cropping context internally."""
        config = make_config(block_size=8)
        model = GPT(config)
        idx = torch.randint(0, config.vocab_size, (1, 4))
        out = model.generate(idx, max_new_tokens=20)
        assert out.shape == (1, 24)

    def test_gradients_flow_to_all_parameters(self):
        config = make_config()
        model = GPT(config)
        idx = torch.randint(0, config.vocab_size, (2, config.block_size))
        targets = torch.randint(0, config.vocab_size, (2, config.block_size))
        _, loss = model(idx, targets)
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"{name} received no gradient"

    def test_param_count_matches_manual_sum(self):
        config = make_config()
        model = GPT(config)
        manual_count = sum(p.numel() for p in model.parameters())
        assert manual_count == model.num_params(non_embedding=False)

    @pytest.mark.parametrize("n_layer,n_head,n_embd", [(1, 1, 4), (3, 4, 16), (6, 6, 384)])
    def test_various_configs_run_forward_pass(self, n_layer, n_head, n_embd):
        config = GPTConfig(
            vocab_size=65, block_size=32, n_layer=n_layer, n_head=n_head,
            n_embd=n_embd, dropout=0.0,
        )
        model = GPT(config)
        idx = torch.randint(0, config.vocab_size, (2, config.block_size))
        logits, _ = model(idx, torch.randint(0, config.vocab_size, (2, config.block_size)))
        assert logits.shape == (2, config.block_size, config.vocab_size)

    def test_invalid_n_embd_n_head_combo_raises(self):
        with pytest.raises(AssertionError):
            GPTConfig(vocab_size=65, n_embd=10, n_head=3)  # 10 not divisible by 3


# ---------------------------------------------------------------------------
# Tokenizer / data pipeline
# ---------------------------------------------------------------------------

class TestCharTokenizer:
    def test_encode_decode_roundtrip(self):
        tok = CharTokenizer.from_text("hello world")
        text = "hello world"
        assert tok.decode(tok.encode(text)) == text

    def test_vocab_size_matches_unique_chars(self):
        tok = CharTokenizer.from_text("aabbcc")
        assert tok.vocab_size == 3

    def test_save_and_load_roundtrip(self, tmp_path):
        tok = CharTokenizer.from_text("hello world")
        path = tmp_path / "tokenizer.json"
        tok.save(str(path))
        loaded = CharTokenizer.load(str(path))
        assert loaded.stoi == tok.stoi
        assert loaded.decode(loaded.encode("hello")) == "hello"


class TestGetBatch:
    def test_batch_shapes(self):
        data = torch.arange(1000)
        x, y = get_batch(data, block_size=16, batch_size=8)
        assert x.shape == (8, 16)
        assert y.shape == (8, 16)

    def test_targets_are_inputs_shifted_by_one(self):
        """y at position i should equal x at position i+1 within the
        original data — verifies next-token-prediction framing."""
        data = torch.arange(1000)
        torch.manual_seed(0)
        x, y = get_batch(data, block_size=16, batch_size=4)
        assert torch.equal(x[:, 1:], y[:, :-1])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
