"""Tests for src/model/transformer.py — GPT model with various configurations."""

import pytest
import torch

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from configs.model_config import ModelConfig
from src.model.transformer import (
    RMSNorm, RotaryEmbedding, CausalSelfAttention, FeedForward,
    TransformerBlock, GPT, _rotate_half, _apply_rotary,
)


# --- Component Tests ---

class TestRMSNorm:
    def test_output_shape(self):
        norm = RMSNorm(64)
        x = torch.randn(2, 10, 64)
        out = norm(x)
        assert out.shape == (2, 10, 64)

    def test_normalized(self):
        norm = RMSNorm(64)
        x = torch.randn(2, 10, 64)
        out = norm(x)
        # RMS of output should be close to 1 (scaled by weight=1)
        rms = out.float().pow(2).mean(-1).sqrt()
        assert rms.mean().item() == pytest.approx(1.0, abs=0.3)


class TestRotaryEmbedding:
    def test_output_shape(self):
        rope = RotaryEmbedding(dim=32, max_seq_len=128)
        cos, sin = rope(64)
        assert cos.shape == (1, 1, 64, 32)
        assert sin.shape == (1, 1, 64, 32)

    def test_cache_extension(self):
        rope = RotaryEmbedding(dim=32, max_seq_len=64)
        cos, sin = rope(128)  # exceeds original max
        assert cos.shape[2] == 128


class TestRotateHalf:
    def test_rotate(self):
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        out = _rotate_half(x)
        assert torch.allclose(out, torch.tensor([-3.0, -4.0, 1.0, 2.0]))


class TestApplyRotary:
    def test_output_shapes(self):
        B, H, T, D = 2, 4, 8, 16
        q = torch.randn(B, H, T, D)
        k = torch.randn(B, H, T, D)
        cos = torch.randn(1, 1, T, D)
        sin = torch.randn(1, 1, T, D)
        q_out, k_out = _apply_rotary(q, k, cos, sin)
        assert q_out.shape == q.shape
        assert k_out.shape == k.shape


class TestCausalSelfAttention:
    @pytest.mark.parametrize("use_flash", [False, True])
    def test_standard_and_flash(self, use_flash):
        attn = CausalSelfAttention(
            d_model=64, n_head=4, block_size=32, dropout=0.0, bias=False,
            use_flash=use_flash,
        )
        x = torch.randn(2, 16, 64)
        out = attn(x)
        assert out.shape == (2, 16, 64)

    def test_mqa(self):
        attn = CausalSelfAttention(
            d_model=64, n_head=4, block_size=32, dropout=0.0, bias=False,
            use_mqa=True,
        )
        x = torch.randn(2, 16, 64)
        out = attn(x)
        assert out.shape == (2, 16, 64)

    def test_rope(self):
        attn = CausalSelfAttention(
            d_model=64, n_head=4, block_size=32, dropout=0.0, bias=False,
            use_rope=True,
        )
        x = torch.randn(2, 16, 64)
        out = attn(x)
        assert out.shape == (2, 16, 64)

    def test_mqa_with_rope(self):
        attn = CausalSelfAttention(
            d_model=64, n_head=4, block_size=32, dropout=0.0, bias=False,
            use_mqa=True, use_rope=True,
        )
        x = torch.randn(2, 8, 64)
        out = attn(x)
        assert out.shape == (2, 8, 64)


class TestFeedForward:
    def test_output_shape(self):
        ff = FeedForward(d_model=64, dropout=0.0, bias=False)
        x = torch.randn(2, 10, 64)
        out = ff(x)
        assert out.shape == (2, 10, 64)


class TestTransformerBlock:
    def test_output_shape(self):
        block = TransformerBlock(
            d_model=64, n_head=4, block_size=32, dropout=0.0, bias=False,
        )
        x = torch.randn(2, 16, 64)
        out = block(x)
        assert out.shape == (2, 16, 64)

    def test_residual_connection(self):
        """Output should differ from input (attention + ffn modify it)."""
        block = TransformerBlock(
            d_model=64, n_head=4, block_size=32, dropout=0.0, bias=False,
        )
        x = torch.randn(2, 16, 64)
        out = block(x)
        assert not torch.allclose(out, x)


# --- Full GPT Model Tests ---

class TestGPT:
    @pytest.fixture
    def tiny_config(self):
        return ModelConfig(
            vocab_size=100, d_model=32, n_layers=2, n_head=4,
            block_size=16, dropout=0.0,
        )

    def test_forward_logits_only(self, tiny_config):
        model = GPT(tiny_config)
        idx = torch.randint(0, 100, (2, 10))
        logits, loss = model(idx)
        assert logits.shape == (2, 10, 100)
        assert loss is None

    def test_forward_with_targets(self, tiny_config):
        model = GPT(tiny_config)
        idx = torch.randint(0, 100, (2, 10))
        targets = torch.randint(0, 100, (2, 10))
        logits, loss = model(idx, targets)
        assert logits.shape == (2, 10, 100)
        assert loss is not None
        assert loss.item() > 0

    def test_forward_with_loss_mask(self, tiny_config):
        model = GPT(tiny_config)
        idx = torch.randint(0, 100, (2, 10))
        targets = torch.randint(0, 100, (2, 10))
        mask = torch.ones(2, 10, dtype=torch.bool)
        mask[:, -3:] = False  # mask last 3 positions
        logits, loss = model(idx, targets, loss_mask=mask)
        assert loss is not None

    def test_generate(self, tiny_config):
        model = GPT(tiny_config)
        model.eval()
        idx = torch.randint(0, 100, (1, 5))
        out = model.generate(idx, max_new_tokens=10)
        assert out.shape == (1, 15)  # 5 prompt + 10 generated

    def test_generate_with_topk(self, tiny_config):
        model = GPT(tiny_config)
        model.eval()
        idx = torch.randint(0, 100, (1, 5))
        out = model.generate(idx, max_new_tokens=5, temperature=0.5, top_k=10)
        assert out.shape == (1, 10)

    def test_count_parameters(self, tiny_config):
        model = GPT(tiny_config)
        count = model.count_parameters()
        assert count > 0
        assert isinstance(count, int)

    def test_weight_tying(self, tiny_config):
        model = GPT(tiny_config)
        assert model.lm_head.weight is model.token_emb.weight

    @pytest.mark.parametrize("attention_type", ["standard", "flash", "mqa"])
    def test_attention_types(self, attention_type):
        config = ModelConfig(
            vocab_size=100, d_model=32, n_layers=2, n_head=4,
            block_size=16, dropout=0.0, attention_type=attention_type,
        )
        model = GPT(config)
        idx = torch.randint(0, 100, (2, 8))
        logits, _ = model(idx)
        assert logits.shape == (2, 8, 100)

    @pytest.mark.parametrize("pos_emb_type", ["learned", "rope"])
    def test_position_embeddings(self, pos_emb_type):
        config = ModelConfig(
            vocab_size=100, d_model=32, n_layers=2, n_head=4,
            block_size=16, dropout=0.0, pos_emb_type=pos_emb_type,
        )
        model = GPT(config)
        if pos_emb_type == "rope":
            assert not hasattr(model, "pos_emb")
        else:
            assert hasattr(model, "pos_emb")
        idx = torch.randint(0, 100, (2, 8))
        logits, _ = model(idx)
        assert logits.shape == (2, 8, 100)

    @pytest.mark.parametrize("init_type", ["gpt2", "t_fixup"])
    def test_init_types(self, init_type):
        config = ModelConfig(
            vocab_size=100, d_model=32, n_layers=2, n_head=4,
            block_size=16, dropout=0.0, init_type=init_type,
        )
        model = GPT(config)
        idx = torch.randint(0, 100, (2, 8))
        logits, _ = model(idx)
        assert logits.shape == (2, 8, 100)

    def test_label_smoothing(self, tiny_config):
        model = GPT(tiny_config)
        model.label_smoothing = 0.1
        idx = torch.randint(0, 100, (2, 10))
        targets = torch.randint(0, 100, (2, 10))
        _, loss_smooth = model(idx, targets)

        model.label_smoothing = 0.0
        _, loss_no_smooth = model(idx, targets)
        # They should differ (label smoothing changes the loss)
        assert loss_smooth.item() != loss_no_smooth.item()

    def test_grad_checkpoint(self, tiny_config):
        model = GPT(tiny_config)
        model.use_grad_checkpoint = True
        model.train()
        idx = torch.randint(0, 100, (2, 8))
        targets = torch.randint(0, 100, (2, 8))
        _, loss = model(idx, targets)
        loss.backward()  # should work with checkpointing

    def test_sequence_too_long_raises(self, tiny_config):
        model = GPT(tiny_config)
        idx = torch.randint(0, 100, (1, tiny_config.block_size + 1))
        with pytest.raises(AssertionError):
            model(idx)

    def test_all_combinations(self):
        """Test a few realistic config combos."""
        combos = [
            {"attention_type": "mqa", "pos_emb_type": "rope", "init_type": "t_fixup"},
            {"attention_type": "flash", "pos_emb_type": "learned", "init_type": "gpt2"},
            {"attention_type": "standard", "pos_emb_type": "rope", "init_type": "gpt2"},
        ]
        for combo in combos:
            config = ModelConfig(
                vocab_size=100, d_model=32, n_layers=2, n_head=4,
                block_size=16, dropout=0.0, **combo,
            )
            model = GPT(config)
            idx = torch.randint(0, 100, (1, 8))
            logits, _ = model(idx)
            assert logits.shape == (1, 8, 100), f"Failed for {combo}"
