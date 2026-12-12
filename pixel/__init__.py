from .configuration_pixel import PixelConfig
from .modeling_pixel import PixelForCausalLM, FusedChunkedCEFn, SinkhornCoarseMHC, CoarseLRAttnRes, TestTimeEngramMemory
from .encoding import Text2PixelColor, PixelColor2Text, encode_text, decode_pixels
from .data import TextDataset, PixelDataCollator
from .trainer import PixelTrainer, register_auto_classes
from .optim import Muon, PortableAdamW, HybridMuonAdamW, WSDScheduler, ModelEMA, zeropower_via_newtonschulz, zeropower_via_polar_express
from .runtime import detect_device, get_amp_config, quantize_int8_dynamic, preset_config, estimate_num_params
from .tsuki import (
    DreamEpisode,
    TsukiConfig,
    DreamReport,
    TsukiDreamer,
    TsukiOverlayStore,
    build_canary_nullspace,
    merge_overlay,
    unmerge_overlay,
    stack_overlays,
)
from .mintzero import (
    SessionTask,
    MultiSessionConfig,
    MultiSessionReport,
    MultiSessionOverlayTrainer,
)
from .posttrain import (
    compute_chatml_assistant_mask,
    ToolCallByteFSM,
    RLVRTask,
    DrGRPOTrainer,
    extract_tool_calls,
    verify_tool_call_rollout,
    compute_dr_grpo_advantages,
    load_rlvr_tasks,
)

__all__ = [
    "PixelConfig",
    "PixelForCausalLM",
    "FusedChunkedCEFn",
    "SinkhornCoarseMHC",
    "CoarseLRAttnRes",
    "TestTimeEngramMemory",
    "Text2PixelColor",
    "PixelColor2Text",
    "encode_text",
    "decode_pixels",
    "TextDataset",
    "PixelDataCollator",
    "PixelTrainer",
    "register_auto_classes",
    "Muon",
    "PortableAdamW",
    "HybridMuonAdamW",
    "WSDScheduler",
    "ModelEMA",
    "zeropower_via_newtonschulz",
    "zeropower_via_polar_express",
    "detect_device",
    "get_amp_config",
    "quantize_int8_dynamic",
    "preset_config",
    "estimate_num_params",
    "DreamEpisode",
    "TsukiConfig",
    "DreamReport",
    "TsukiDreamer",
    "TsukiOverlayStore",
    "build_canary_nullspace",
    "merge_overlay",
    "unmerge_overlay",
    "stack_overlays",
    "SessionTask",
    "MultiSessionConfig",
    "MultiSessionReport",
    "MultiSessionOverlayTrainer",
    "compute_chatml_assistant_mask",
    "ToolCallByteFSM",
    "RLVRTask",
    "DrGRPOTrainer",
    "extract_tool_calls",
    "verify_tool_call_rollout",
    "compute_dr_grpo_advantages",
    "load_rlvr_tasks",
]
