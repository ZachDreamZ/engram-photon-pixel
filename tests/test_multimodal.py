import json
import os
import sys
import tempfile

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pixel import PixelConfig, PixelForCausalLM, preset_config
import train


def _tiny_mm_config():
    return PixelConfig(
        macro_patch=3,
        coarse_chunk=2,
        level3_chunk=1,
        adaptive_pool=True,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        local_hidden_size=32,
        local_num_layers=1,
        max_position_embeddings=128,
        coarse_loops=2,
        ngpt_coarse=True,
        coarse_mhc=True,
        coarse_attn_res=True,
        vision_enabled=True,
        vision_hidden_size=32,
        vision_num_layers=2,
        vision_num_heads=4,
        vision_intermediate_size=64,
        vision_patch_size=14,
        vision_pool_size=2,
        vision_image_size=56,
    )


def test_multimodal_forward_and_chunked_loss():
    cfg = _tiny_mm_config()
    model = PixelForCausalLM(cfg).eval()
    pix = torch.randint(32, 122, (2, 12, 3), dtype=torch.float32)
    imgs = torch.rand(2, 3, 56, 56)

    out_full = model(pixel_values=pix, labels=pix, images=imgs)
    assert out_full.loss is not None and torch.isfinite(out_full.loss)
    assert out_full.logits.shape == (2, 12, 3, 256)

    out_chunked = model(pixel_values=pix, labels=pix, chunked_loss_bytes=12, images=imgs)
    assert torch.isfinite(out_chunked.loss)
    assert abs(float(out_full.loss) - float(out_chunked.loss)) < 1e-4

    # Text-only backward compatibility when images=None
    out_text = model(pixel_values=pix, labels=pix, images=None)
    assert torch.isfinite(out_text.loss)


def test_multimodal_multi_image_and_arbitrary_res():
    cfg = _tiny_mm_config()
    model = PixelForCausalLM(cfg).eval()
    pix = torch.randint(32, 122, (1, 12, 3), dtype=torch.float32)
    # 2 images at non-square 42x70 resolution (3x5 patches -> padded to 4x6 -> 2x3=6 pooled + 2 boundaries = 8 tokens/img)
    imgs = torch.rand(1, 2, 3, 42, 70)
    vis = model.encode_images(imgs)
    assert vis.shape == (1, 16, 64)
    out = model(pixel_values=pix, labels=pix, images=imgs)
    assert torch.isfinite(out.loss)


def test_multimodal_cached_generation_matches_uncached():
    torch.manual_seed(0)
    cfg = _tiny_mm_config()
    model = PixelForCausalLM(cfg).eval()
    pix = torch.randint(32, 122, (1, 12, 3), dtype=torch.float32)
    imgs = torch.rand(1, 3, 56, 56)

    g_cached = model.generate_pixels(pix, max_new_pixels=4, temperature=0.0, use_cache=True, speculative=False, images=imgs)
    g_uncached = model.generate_pixels(pix, max_new_pixels=4, temperature=0.0, use_cache=False, images=imgs)
    assert torch.equal(g_cached, g_uncached)


def test_50m_l18_mm_preset_and_init_from_text_upgrade():
    mm_cfg = preset_config("50m_l18_mm")
    assert mm_cfg.vision_enabled is True
    assert mm_cfg.hidden_size == 512

    with tempfile.TemporaryDirectory() as tmp:
        # 1. Save a tiny text-only checkpoint
        text_cfg = _tiny_mm_config()
        text_cfg.vision_enabled = False
        text_model = PixelForCausalLM(text_cfg)
        ckpt_dir = os.path.join(tmp, "text_ckpt")
        text_model.save_pretrained(ckpt_dir)

        # 2. Create tiny multimodal manifest (image + text)
        img_path = os.path.join(tmp, "sample.png")
        Image.fromarray(np.full((56, 56, 3), 128, dtype=np.uint8)).save(img_path)
        manifest = os.path.join(tmp, "mm.jsonl")
        with open(manifest, "w", encoding="utf-8") as f:
            for i in range(4):
                f.write(json.dumps({"image": img_path, "text": f"<|im_start|>user\nDescribe {i}\n<|im_end|>\n"}) + "\n")

        # 3. Verify MultimodalCorpus + freeze-backbone training runs cleanly
        mm_model = PixelForCausalLM(_tiny_mm_config())
        sd = text_model.state_dict()
        missing, unexpected = mm_model.load_state_dict(sd, strict=False)
        assert len(unexpected) == 0
        assert any(k.startswith("vision_encoder.") for k in missing)

        out_dir = os.path.join(tmp, "mm_run")
        train.main([
            "--mm-manifest", manifest,
            "--init-from", ckpt_dir,
            "--image-size", "56",
            "--batch-size", "2",
            "--grad-accum", "1",
            "--steps", "2",
            "--save-every", "2",
            "--eval-every", "0",
            "--freeze-backbone",
            "--device", "cpu",
            "--output-dir", out_dir,
        ])
        assert os.path.isfile(os.path.join(out_dir, "last", "model.safetensors"))


def test_50m_mm_254k_token_efficiency_and_image_flow():
    cfg = preset_config("50m_mm_254k")
    assert cfg.max_position_embeddings * 3 == 254016
    assert cfg.rope_theta == 500000.0
    assert cfg.vision_pool_size == 4
    assert cfg.image_gen_enabled is True

    # Verify 4x4 pooling compresses 224x224 (16x16 patches) -> 16 + 2 boundary tokens = 18 tokens
    small_cfg = _tiny_mm_config()
    small_cfg.vision_pool_size = 4
    small_cfg.image_gen_enabled = True
    small_cfg.image_gen_size = 32
    small_cfg.image_gen_patch_size = 8
    small_cfg.image_gen_dim = 64
    small_cfg.image_gen_layers = 2
    small_cfg.image_gen_heads = 4
    m = PixelForCausalLM(small_cfg)

    vis = m.encode_images(torch.rand(1, 3, 224, 224))
    assert vis.shape == (1, 18, 64)

    pix = torch.randint(32, 122, (2, 12, 3), dtype=torch.float32)
    imgs = torch.rand(2, 3, 32, 32)
    flow_loss = m.compute_image_flow_loss(pix, imgs)
    assert torch.isfinite(flow_loss)
    flow_loss.backward()

    gen = m.generate_image("a red square", steps=3)
    assert gen.shape == (1, 3, 32, 32)
    assert gen.dtype == torch.uint8
