"""Acceleration skills -- phase 2.

Encodes the composable inference-acceleration stack with grounded impact
numbers from the acceleration report (video-dit-inference-acceleration-report.md):
  * step distillation (CoDMD 50->4 ~25x; Dynamic-in-Few-Step 30x; LTX-2.3
    default ~30-step -> 4-8 step LightX2V)
  * cross-step caching (TeaCache 1.6-4.0x via threshold 0.05->0.25, -0.07%
    VBench at 4.41x; device-agnostic)
  * quantized attention (SageAttention v1 2.5x / v2 3x FA2 on 4090 / v3 5x on
    5090 FP4; consumer NVIDIA only)
  * quantization (GGUF Q4_K_M Wan14B 29->10 GB; NVFP4 3x on 5090; INT8 edge NPU)
  * VAE tiling (HunyuanVideo 32 GB -> 8 GB; speedup 0.9)
  * offload / block-swap (Kijai 14B Wan 20/40 blocks ~16 GB; <5 GB with context
    window; speedup 0.6)
  * compile / graph (torch.compile 1.5x FLUX / 20-40% video; TensorRT 2.5x
    backbone Firefly)

Each skill subclasses vdg.core.contracts.Skill (kind="accel") and registers
via @register_skill. Importing this package imports every submodule so the
decorated classes self-register in REGISTRY.
"""
from __future__ import annotations

from . import (
    compile_graph,
    offload,
    quantization,
    sage_attention,
    step_distill,
    teacache,
    vae_tiling,
)

__all__ = [
    "teacache",
    "sage_attention",
    "quantization",
    "step_distill",
    "vae_tiling",
    "offload",
    "compile_graph",
]
