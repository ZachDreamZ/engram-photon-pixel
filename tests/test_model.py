import pytest
import torch
from pixel import PixelConfig, PixelForCausalLM


def test_forward_loss():
    cfg = PixelConfig(
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=96,
        max_position_embeddings=24,
    )
    model = PixelForCausalLM(cfg)
    x = torch.randint(0, 256, (2, 18, 3)).float()
    out = model(pixel_values=x, labels=x)
    assert out.logits.shape == (2, 18, 3, 256)
    assert out.loss.ndim == 0


@pytest.mark.parametrize(
    "macro_patch,coarse_chunk,level3_chunk,seq_len,use_hash",
    [
        (1, 1, 1, 10, False),
        (3, 1, 1, 12, True),
        (3, 2, 1, 13, True),
        (3, 2, 2, 12, True),
        (3, 2, 2, 17, True),
        (3, 2, 2, 24, False),
        (4, 2, 2, 20, True),
    ],
)
def test_strict_causality(macro_patch, coarse_chunk, level3_chunk, seq_len, use_hash):
    """Verify perturbing byte (p, c) never affects any logit predicting byte <= (p, c),
    across 1-level Ultra, 2-level L/18 PHOTON, and 3-level L/36 Engram-PHOTON (with & without hash n-grams)."""
    torch.manual_seed(0)
    cfg = PixelConfig(
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=64,
        max_position_embeddings=32,
        macro_patch=macro_patch,
        coarse_chunk=coarse_chunk,
        level3_chunk=level3_chunk,
        use_hash_ngrams=use_hash,
    )
    model = PixelForCausalLM(cfg).eval()
    x = torch.randint(0, 256, (2, seq_len, 3)).float()
    with torch.no_grad():
        base = model(pixel_values=x).logits
        assert base.shape == (2, seq_len, 3, 256)
        base_flat = base[:, :-1].reshape(2, -1, 256)
        for target_byte in (3, 4, 5, 6, 8, 9, 12, 17, 18, 35, 36, 37, seq_len * 3 - 1):
            if target_byte >= seq_len * 3:
                continue
            x2 = x.clone()
            p, c = divmod(target_byte, 3)
            x2[:, p, c] = (x2[:, p, c] + 77) % 256
            alt_flat = model(pixel_values=x2).logits[:, :-1].reshape(2, -1, 256)
            k_max = target_byte - 3
            diff = (base_flat[:, : k_max + 1] - alt_flat[:, : k_max + 1]).abs().max().item()
            assert diff == 0.0, f"Causality violation (mp={macro_patch}, c2={coarse_chunk}, c3={level3_chunk}, T={seq_len}) at byte {target_byte}: {diff}"


@pytest.mark.parametrize("level3_chunk,prompt_len", [(1, 6), (1, 11), (2, 12), (2, 15), (2, 23)])
def test_photon_cached_generation_equivalence(level3_chunk, prompt_len):
    """Verify 2-level (L/18) and 3-level (L/36) Engram-PHOTON KV-cached generation matches uncached forward() identically."""
    torch.manual_seed(7)
    cfg = PixelConfig(
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=1,
        intermediate_size=64,
        max_position_embeddings=48,
        macro_patch=3,
        coarse_chunk=2,
        level3_chunk=level3_chunk,
        share_kv=True,
        use_hash_ngrams=True,
    )
    model = PixelForCausalLM(cfg).eval()
    prefix = torch.randint(32, 126, (2, prompt_len, 3)).float()
    gen_cached = model.generate_pixels(prefix, max_new_pixels=13, temperature=0.0, top_k=0, use_cache=True)
    gen_uncached = model.generate_pixels(prefix, max_new_pixels=13, temperature=0.0, top_k=0, use_cache=False)
    assert torch.equal(gen_cached, gen_uncached), f"Cached vs uncached mismatch (c3={level3_chunk}, prompt={prompt_len})"


def test_gradient_checkpointing():
    cfg = PixelConfig(
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=24,
        macro_patch=3,
        coarse_chunk=2,
        level3_chunk=2,
    )
    model = PixelForCausalLM(cfg)
    model.gradient_checkpointing_enable()
    model.train()
    x = torch.randint(0, 256, (2, 18, 3)).float()
    loss = model(pixel_values=x, labels=x).loss
    loss.backward()
    assert model.byte_embed.weight.grad is not None
    assert model.ngram_embed.tables[0].weight.grad is not None


def test_legacy_compatibility():
    cfg = PixelConfig(
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=96,
        max_position_embeddings=12,
        architecture="legacy",
    )
    model = PixelForCausalLM(cfg)
    x = torch.randint(0, 256, (2, 12, 3)).float()
    out = model(pixel_values=x, labels=x)
    assert out.logits.shape == (2, 12, 3, 256)
    assert out.loss.ndim == 0


def test_generate_and_save_reload(tmp_path):
    cfg = PixelConfig(
        hidden_size=48,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=32,
        macro_patch=3,
        coarse_chunk=2,
        level3_chunk=2,
    )
    model = PixelForCausalLM(cfg).eval()
    prefix = torch.randint(32, 126, (1, 14, 3)).float()
    gen = model.generate_pixels(prefix, max_new_pixels=6, temperature=0.0, top_k=0)
    assert gen.shape == (1, 20, 3)

    text = model.generate_text("Hello world, Engram-PHOTON L/36!", max_new_pixels=5, temperature=0.0, top_k=0)
    assert isinstance(text, str) and len(text) >= 12

    save_dir = tmp_path / "pixel-ckpt"
    model.save_pretrained(save_dir)
    reloaded = PixelForCausalLM.from_pretrained(save_dir).eval()
    with torch.no_grad():
        diff = (model(pixel_values=prefix).logits - reloaded(pixel_values=prefix).logits).abs().max().item()
    assert diff < 1e-5
