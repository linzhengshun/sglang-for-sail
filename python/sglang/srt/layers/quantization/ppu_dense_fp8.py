"""Online channel-wise FP8 for PPU dense projections."""

import logging

import torch
from torch import nn

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.fp8_utils import gemm_nt_f8f8bf16
from sglang.srt.layers.quantization.unquant import (
    UnquantizedEmbeddingMethod,
    UnquantizedLinearMethod,
)
from sglang.srt.runtime_context import get_parallel, get_platform
from sglang.srt.utils import get_device_sm

_DENSE_FP8_PROJECTIONS = frozenset(
    {
        "gate_up_proj",
        "down_proj",
        "routed_expert_up_proj",
        "qkv_proj",
        "fused_qkvg_proj",
        "fused_qkvgbfa_proj",
        "fused_qkvbfg_a_proj",
        "fused_bfg_a_proj",
        "fused_qkv_a_proj_with_mqa",
        "q_proj",
        "q_a_proj",
        "q_b_proj",
        "kv_a_proj_with_mqa",
        "o_proj",
        "eh_proj",
        "lm_head",
        "weights_proj",
        "wk_weights_proj",
        "wk",
        "f_a_proj",
        "f_b_proj",
        "b_proj",
        "g_a_proj",
        "g_b_proj",
    }
)

_GLM5_NEXT_KDA_LEAVES = frozenset(
    {
        "fused_bfg_a_proj",
        "qkv_proj",
        "o_proj",
        "f_a_proj",
        "f_b_proj",
        "b_proj",
        "g_a_proj",
        "g_b_proj",
    }
)
_GLM5_NEXT_KPOOL_LEAVES = frozenset({"wq_b", "wk", "index_kpool_compress_gate"})


class PPUDenseFP8Method(UnquantizedLinearMethod):
    channelwise_ppu_fp8 = True

    def process_weights_after_loading(self, layer):
        if layer.weight.dtype == torch.float8_e4m3fn:
            return
        weight, scale = sglang_per_token_quant_fp8(layer.weight.data.contiguous())
        layer.weight.data = weight
        layer.register_buffer("ppu_channel_scale", scale)

    def apply(self, layer, x, bias=None):
        data = x[0] if isinstance(x, tuple) else x
        output = data.new_empty(
            (*data.shape[:-1], layer.weight.shape[0]), dtype=torch.bfloat16
        )
        return self.apply_into(layer, x, output, bias)

    def apply_into(self, layer, x, output, bias=None):
        data = x[0] if isinstance(x, tuple) else x
        if data.numel() == 0:
            return output
        if isinstance(x, tuple):
            q, scale = x[:2]
        else:
            flat = x.reshape(-1, x.shape[-1]).contiguous()
            q, scale = sglang_per_token_quant_fp8(flat)
        shape = (q.shape[0], layer.weight.shape[0])
        target = (
            output.view(shape) if output.is_contiguous() else output.new_empty(shape)
        )
        gemm_nt_f8f8bf16(q, scale, layer.weight, layer.ppu_channel_scale, target)
        if bias is not None:
            target.add_(bias)
        if not output.is_contiguous():
            output.copy_(target.view_as(output))
        return output


def _is_quantizable_bf16_weight(weight) -> bool:
    return (
        weight is not None
        and weight.ndim == 2
        and weight.dtype == torch.bfloat16
        and weight.shape[0] > 0
        and weight.shape[1] % 16 == 0
    )


def enable_ppu_dense_fp8(layers, *, allowed_leaves=None):
    from sglang.srt.layers import deep_gemm_wrapper
    from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool

    if get_device_sm() < 89 or not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        raise ValueError("PPU online W8A8 requires FP8 support and JIT DeepGEMM")

    parallel = get_parallel()
    replicated_q = set()
    if parallel.dcp_enabled and parallel.dcp_replicate_q_proj:
        from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA

        # DCP keeps the replicated Q projection weights in BF16.
        replicated_q = {
            attn.q_b_proj if attn.has_q_b_proj else attn.q_proj
            for attn in layers.modules()
            if isinstance(attn, DeepseekV2AttentionMLA)
        }

    count = 0
    kpool_indexers = [
        module for module in layers.modules() if isinstance(module, IndexerKPool)
    ]
    kpool_projections = {
        projection
        for indexer in kpool_indexers
        for projection in (indexer.wq_b, indexer.wk)
    }
    if (
        allowed_leaves is not None
        and "index_kpool_compress_gate" in allowed_leaves
    ):
        for indexer in kpool_indexers:
            if getattr(indexer, "quant_method", None) is None and _is_quantizable_bf16_weight(
                indexer.index_kpool_compress_gate
            ):
                indexer.quant_method = PPUDenseFP8Method()
                count += 1

    for name, layer in layers.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if allowed_leaves is not None and leaf not in allowed_leaves:
            continue
        indexer_projection = leaf in (
            "wq_b",
            "wk",
            "weights_proj",
            "wk_weights_proj",
        ) and (".indexer." in name or layer in kpool_projections)
        router = name.endswith(".mlp.gate")
        if not router and not indexer_projection and (
            leaf not in _DENSE_FP8_PROJECTIONS or ".indexer." in name
        ):
            continue
        if layer in replicated_q:
            continue
        method = getattr(layer, "quant_method", None)
        if not router and type(method) not in (
            UnquantizedLinearMethod,
            UnquantizedEmbeddingMethod,
        ):
            continue
        if leaf == "lm_head":
            from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

            if not isinstance(layer, ParallelLMHead):
                continue
        if _is_quantizable_bf16_weight(getattr(layer, "weight", None)):
            layer.quant_method = PPUDenseFP8Method()
            count += 1
    logging.getLogger(__name__).info(
        "Enabled channel-wise W8A8 on %d PPU dense projections", count
    )


def maybe_enable_ppu_dense_fp8(
    model: nn.Module, *, glm5_next: bool = False, include_eh_proj: bool = False
) -> None:
    if not get_platform().is_ppu:
        return
    dense_mode = envs.SGLANG_PPU_DENSE_GEMM_MODE.get()
    if dense_mode == "bf16":
        return
    if dense_mode != "w8a8":
        raise ValueError(f"Unsupported PPU dense GEMM mode: {dense_mode}")

    if not glm5_next:
        enable_ppu_dense_fp8(model)
        return

    from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool
    from sglang.srt.models.glm5_next import Glm5NextLinearAttention

    kda_layers = nn.ModuleList(
        module
        for module in model.modules()
        if isinstance(module, Glm5NextLinearAttention)
    )
    enable_ppu_dense_fp8(kda_layers, allowed_leaves=_GLM5_NEXT_KDA_LEAVES)
    kpool_indexers = nn.ModuleList(
        module for module in model.modules() if isinstance(module, IndexerKPool)
    )
    enable_ppu_dense_fp8(kpool_indexers, allowed_leaves=_GLM5_NEXT_KPOOL_LEAVES)
    head_leaves = {"eh_proj", "lm_head"} if include_eh_proj else {"lm_head"}
    enable_ppu_dense_fp8(model, allowed_leaves=head_leaves)
