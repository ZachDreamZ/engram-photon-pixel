import torch

from pixel import (
    PixelConfig,
    PixelForCausalLM,
    UTF8TransitionFSM,
    encode_text,
)


def test_utf8_transition_fsm_validity():
    fsm = UTF8TransitionFSM()
    m0 = fsm.valid_mask()
    assert m0[0x41] and not m0[0x80] and not m0[0xC0] and not m0[0xF5]

    # 2-byte UTF-8: U+00E9 ('é' -> C3 A9)
    fsm.advance(0xC3)
    m2 = fsm.valid_mask()
    assert m2[0xA9] and not m2[0x41] and not m2[0xC3]
    fsm.advance(0xA9)
    assert fsm.expected_cont == 0

    # 3-byte overlong guard after 0xE0: must be >= 0xA0
    fsm.advance(0xE0)
    m3_e0 = fsm.valid_mask()
    assert not m3_e0[0x80] and not m3_e0[0x9F] and m3_e0[0xA0]
    fsm.reset()

    # 3-byte surrogate guard after 0xED: must be <= 0x9F
    fsm.advance(0xED)
    m3_ed = fsm.valid_mask()
    assert m3_ed[0x9F] and not m3_ed[0xA0]
    fsm.reset()

    # 4-byte >U+10FFFF guard after 0xF4: must be <= 0x8F
    fsm.advance(0xF4)
    m4_f4 = fsm.valid_mask()
    assert m4_f4[0x8F] and not m4_f4[0x90]


def test_omni_audio_video_and_utf8_generation():
    cfg = PixelConfig(
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=96,
        max_position_embeddings=64,
        macro_patch=3,
        coarse_chunk=2,
        level3_chunk=1,
        vision_enabled=True,
        vision_hidden_size=32,
        vision_num_layers=1,
        vision_num_heads=4,
        vision_intermediate_size=64,
        vision_patch_size=8,
        vision_pool_size=2,
        vision_image_size=32,
        audio_enabled=True,
        audio_patch_samples=160,
        audio_hidden_size=32,
        audio_num_layers=1,
        audio_num_heads=4,
        audio_max_patches=64,
    )
    model = PixelForCausalLM(cfg).eval()

    px = encode_text("Describe audio and video:").float().unsqueeze(0)
    # Pad to >= 6 pixels for 2-level coarse
    if px.size(1) < 12:
        px = torch.cat([px, torch.zeros(1, 12 - px.size(1), 3)], dim=1)

    img = torch.randint(0, 256, (1, 3, 32, 32), dtype=torch.float32)
    vid = torch.randint(0, 256, (1, 3, 3, 32, 32), dtype=torch.float32)
    aud_pcm16 = torch.randint(-32768, 32767, (1, 640), dtype=torch.int16)

    out = model(pixel_values=px, labels=px, images=img, video=vid, audio=aud_pcm16)
    assert out.loss is not None and torch.isfinite(out.loss)

    # Cached generation with all 3 modalities + UTF-8 transition masking
    txt = model.generate_text(
        "Hello omni:",
        max_new_pixels=4,
        temperature=0.8,
        top_k=32,
        images=img,
        video=vid,
        audio=aud_pcm16,
        constrain_utf8=True,
    )
    assert isinstance(txt, str)
    # Must encode/decode cleanly as strict UTF-8 (no replacement chars)
    assert "\ufffd" not in txt

    # Uncached path with constrain_utf8=True
    gen_px = model.generate_pixels(
        px,
        max_new_pixels=2,
        use_cache=False,
        images=img,
        video=vid,
        audio=aud_pcm16,
        constrain_utf8=True,
    )
    assert gen_px.shape[1] == px.shape[1] + 2
