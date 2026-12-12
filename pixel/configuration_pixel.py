from transformers import PretrainedConfig


class PixelConfig(PretrainedConfig):
    model_type = "pixel"

    def __init__(
        self,
        hidden_size=384,
        num_hidden_layers=6,
        num_attention_heads=6,
        num_key_value_heads=None,
        intermediate_size=1536,
        max_position_embeddings=1024,
        channels=3,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        initializer_range=0.02,
        layer_norm_eps=1e-5,
        architecture="hyperpixel",
        macro_patch=3,
        coarse_chunk=2,
        level3_chunk=2,
        num_fine_layers=None,
        share_kv=True,
        use_hash_ngrams=True,
        ngram_orders=(2, 3, 4),
        ngram_table_size=512,
        out_ngram_skip=True,
        engram_gate=False,
        local_hidden_size=None,
        local_num_layers=1,
        local_kernel_size=8,
        hybrid_global=True,
        global_conv_kernel=4,
        zero_fuse=True,
        rope_theta=10000.0,
        skip_ngram=False,
        coarse_mhc=False,
        coarse_attn_res=False,
        coarse_loops=1,
        coarse_max_loops=4,
        loop_rectified=False,
        last_loop_kv=True,
        ngpt_coarse=False,
        coarse_swa_window=0,
        dms_kv=False,
        dms_window=16,
        mtp_horizon=0,
        coarse_adaptive_halt=False,
        coarse_halt_threshold=0.99,
        coarse_ponder_weight=0.01,
        adaptive_pool=False,
        vision_enabled=False,
        vision_hidden_size=384,
        vision_num_layers=6,
        vision_num_heads=6,
        vision_intermediate_size=1024,
        vision_patch_size=14,
        vision_pool_size=2,
        vision_image_size=224,
        audio_enabled=False,
        audio_sample_rate=16000,
        audio_patch_samples=320,
        audio_hidden_size=256,
        audio_num_layers=2,
        audio_num_heads=4,
        audio_max_patches=1024,
        image_gen_enabled=False,
        image_gen_size=64,
        image_gen_patch_size=8,
        image_gen_dim=256,
        image_gen_layers=4,
        image_gen_heads=4,
        moe_num_experts=0,
        moe_top_k=2,
        moe_latent_dim=0,
        moe_expert_ffn=0,
        moe_shared_ffn=0,
        dflash_enabled=False,
        dflash_dim=256,
        dflash_layers=2,
        dflash_block_size=8,
        gated_attn=False,
        value_residual=False,
        canon_layers=False,
        ouro_loop_loss=False,
        ouro_kl_weight=0.02,
        **kwargs,
    ):
        if channels != 3:
            raise ValueError("Pixel requires 3 RGB channels")
        if hidden_size % num_attention_heads:
            raise ValueError("hidden_size must divide by num_attention_heads")
        if architecture not in ("hyperpixel", "legacy"):
            raise ValueError("architecture must be 'hyperpixel' or 'legacy'")
        if macro_patch < 1:
            raise ValueError("macro_patch must be >= 1")
        if coarse_chunk < 1:
            raise ValueError("coarse_chunk must be >= 1")
        if level3_chunk < 1:
            raise ValueError("level3_chunk must be >= 1")
        if coarse_loops < 1:
            raise ValueError("coarse_loops must be >= 1")
        if coarse_max_loops < coarse_loops:
            coarse_max_loops = coarse_loops
        if coarse_swa_window < 0:
            raise ValueError("coarse_swa_window must be >= 0")
        if dms_window < 1:
            raise ValueError("dms_window must be >= 1")
        if mtp_horizon < 0:
            raise ValueError("mtp_horizon must be >= 0")
        if num_key_value_heads is None:
            num_key_value_heads = 1 if coarse_chunk >= 2 else max(1, num_attention_heads // 2)
        if num_attention_heads % num_key_value_heads:
            raise ValueError("num_attention_heads must divide by num_key_value_heads")
        if local_hidden_size is None:
            local_hidden_size = max(16, (hidden_size * 2) // 3) if macro_patch >= 2 else hidden_size
        if num_fine_layers is None:
            if coarse_chunk >= 2 and level3_chunk >= 2 and num_hidden_layers >= 3:
                num_fine_layers = max(1, (num_hidden_layers - 2) // 2)
            elif coarse_chunk >= 2 and num_hidden_layers >= 2:
                num_fine_layers = num_hidden_layers // 2
            else:
                num_fine_layers = 0

        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.channels = channels
        self.hidden_dropout = hidden_dropout
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.architecture = architecture
        self.macro_patch = macro_patch
        self.coarse_chunk = coarse_chunk
        self.level3_chunk = level3_chunk
        self.num_fine_layers = num_fine_layers
        self.share_kv = share_kv
        self.use_hash_ngrams = use_hash_ngrams
        self.ngram_orders = list(ngram_orders)
        self.ngram_table_size = ngram_table_size
        self.out_ngram_skip = out_ngram_skip
        self.engram_gate = engram_gate
        self.local_hidden_size = local_hidden_size
        self.local_num_layers = local_num_layers
        self.local_kernel_size = local_kernel_size
        self.hybrid_global = hybrid_global
        self.global_conv_kernel = global_conv_kernel
        self.zero_fuse = zero_fuse
        self.rope_theta = rope_theta
        self.skip_ngram = skip_ngram
        self.coarse_mhc = coarse_mhc
        self.coarse_attn_res = coarse_attn_res
        self.coarse_loops = coarse_loops
        self.coarse_max_loops = coarse_max_loops
        self.loop_rectified = bool(loop_rectified)
        self.last_loop_kv = last_loop_kv
        self.ngpt_coarse = ngpt_coarse
        self.coarse_swa_window = coarse_swa_window
        self.dms_kv = dms_kv
        self.dms_window = dms_window
        self.mtp_horizon = mtp_horizon
        self.coarse_adaptive_halt = bool(coarse_adaptive_halt)
        self.coarse_halt_threshold = float(coarse_halt_threshold)
        self.coarse_ponder_weight = float(coarse_ponder_weight)
        self.adaptive_pool = bool(adaptive_pool)
        self.vision_enabled = bool(vision_enabled)
        self.vision_hidden_size = int(vision_hidden_size)
        self.vision_num_layers = int(vision_num_layers)
        self.vision_num_heads = int(vision_num_heads)
        self.vision_intermediate_size = int(vision_intermediate_size)
        self.vision_patch_size = int(vision_patch_size)
        self.vision_pool_size = int(vision_pool_size)
        self.vision_image_size = int(vision_image_size)
        self.audio_enabled = bool(audio_enabled)
        self.audio_sample_rate = int(audio_sample_rate)
        self.audio_patch_samples = int(audio_patch_samples)
        self.audio_hidden_size = int(audio_hidden_size)
        self.audio_num_layers = int(audio_num_layers)
        self.audio_num_heads = int(audio_num_heads)
        self.audio_max_patches = int(audio_max_patches)
        self.image_gen_enabled = bool(image_gen_enabled)
        self.image_gen_size = int(image_gen_size)
        self.image_gen_patch_size = int(image_gen_patch_size)
        self.image_gen_dim = int(image_gen_dim)
        self.image_gen_layers = int(image_gen_layers)
        self.image_gen_heads = int(image_gen_heads)
        self.moe_num_experts = int(moe_num_experts)
        self.moe_top_k = int(moe_top_k)
        self.moe_latent_dim = int(moe_latent_dim)
        self.moe_expert_ffn = int(moe_expert_ffn)
        self.moe_shared_ffn = int(moe_shared_ffn)
        self.dflash_enabled = bool(dflash_enabled)
        self.dflash_dim = int(dflash_dim)
        self.dflash_layers = int(dflash_layers)
        self.dflash_block_size = int(dflash_block_size)
        self.gated_attn = bool(gated_attn)
        self.value_residual = bool(value_residual)
        self.canon_layers = bool(canon_layers)
        self.ouro_loop_loss = bool(ouro_loop_loss)
        self.ouro_kl_weight = float(ouro_kl_weight)
        super().__init__(**kwargs)
