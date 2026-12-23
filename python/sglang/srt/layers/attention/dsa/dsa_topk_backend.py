from __future__ import annotations

import functools
import inspect
import logging
from enum import Enum, IntEnum, auto
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_spec
from sglang.srt.utils.device import is_sail

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

_FLASHINFER_TIE_BREAK_VALUES = {
    "small": 1,
    "large": 2,
}


_DEEPSELECT_DECODE_HIT = "__deepselect_decode_hit__"
_DEEPSELECT_KPOOL_HIT = "__deepselect_kpool_hit__"
# Rows the decode fusion serves: PAGED calls with fewer rows than this are
# decode-shaped and fall through to the fused wheel route.
_DECODE_PAGED_MAX_ROWS = 512
_DEEPSELECT_LOGGED: set = set()
logger = logging.getLogger(__name__)


class TopkTransformMethod(IntEnum):
    # Transform topk indices to indices to the page table (page_size = 1)
    PAGED = auto()
    # Transform topk indices to indices to ragged kv (non-paged)
    RAGGED = auto()


@functools.cache
def _deep_select_wheel_available() -> bool:
    """Whether the precompiled PPU DeepSelect wheel can rank bf16 scores."""
    try:
        from sglang.kernels.ops.attention.deep_select import _wheel_available
    except ImportError:
        return False
    return _wheel_available()


def _sail_topk_fp32(logits: torch.Tensor) -> torch.Tensor:
    """Cast BF16 losslessly with 16-byte row alignment for fused/v2 Top-K."""
    width = logits.shape[1]
    if width % 4 == 0:
        return logits.float()
    aligned_width = (width + 3) // 4 * 4
    output = torch.empty(
        (logits.shape[0], aligned_width), dtype=torch.float32, device=logits.device
    )[:, :width]
    return output.copy_(logits)


class DSATopKBackend(Enum):
    SGL_KERNEL = "sgl-kernel"
    TORCH = "torch"
    FLASHINFER = "flashinfer"

    @classmethod
    def resolve(cls, model_runner: ModelRunner) -> DSATopKBackend:
        """Resolve the DSA top-k backend for one model runner.

        ``--dsa-topk-backend`` selects the target backend, while
        ``--speculative-dsa-topk-backend`` independently selects the draft.
        """
        if model_runner.is_draft_worker:
            return cls(get_spec().speculative_dsa_topk_backend)
        return cls(get_exec().kernel.dsa_topk_backend)

    def is_sgl_kernel(self) -> bool:
        return self == DSATopKBackend.SGL_KERNEL

    def is_torch(self) -> bool:
        return self == DSATopKBackend.TORCH

    def is_flashinfer(self) -> bool:
        return self == DSATopKBackend.FLASHINFER

    def should_use_topk_v2(self) -> bool:
        return self.is_sgl_kernel() and envs.SGLANG_OPT_USE_TOPK_V2.get()

    def topk_func(
        self,
        score: torch.Tensor,
        lengths: torch.Tensor,
        topk: int,
        row_starts: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (
            is_sail()
            and score.dtype == torch.bfloat16
            and self.is_sgl_kernel()
            and row_starts is None
            and _deep_select_wheel_available()
        ):
            # Decode-shaped rows: DeepSelect ranks bf16 directly and returns the
            # same raw int32 indices with -1 padding as fast_topk_v2, so the
            # _sail_topk_fp32 staging copy (fixed max shape inside the captured
            # decode graphs) is skipped entirely.
            from sglang.kernels.ops.attention.deep_select import (
                topk as deep_select_topk,
            )

            return deep_select_topk(
                score,
                topk,
                end=lengths,
                indices_type=torch.int32,
                idx_oob_fill_value=-1,
            )[1]
        if is_sail() and score.dtype == torch.bfloat16 and self.is_sgl_kernel():
            score = _sail_topk_fp32(score)
        if self.is_sgl_kernel():
            from sgl_kernel import fast_topk_v2

            return fast_topk_v2(score, lengths, topk, row_starts=row_starts)
        if self.is_torch():
            return _topk_unfused(
                score,
                lengths,
                topk,
                row_starts=row_starts,
                topk_op=torch.topk,
                topk_op_kwargs={"dim": -1},
            )
        if self.is_flashinfer():
            import flashinfer

            return _topk_unfused(
                score,
                lengths,
                topk,
                row_starts=row_starts,
                topk_op=flashinfer.top_k,
                topk_op_kwargs={
                    "sorted": False,
                    "deterministic": envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.get(),
                    "tie_break": _flashinfer_tie_break_value(),
                    "dsa_graph_safe": True,
                },
            )
        raise RuntimeError(f"Unsupported {self = }.")

    def _topk_transform_dsv4_bf16(
        self,
        logits: torch.Tensor,
        seq_lens_topk: torch.Tensor,
        page_table_size_1: torch.Tensor,
        cu_seqlens_q_topk: torch.Tensor,
        topk: int,
        ks: Optional[torch.Tensor],
        row_to_batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """PAGED topk via dsv4's bf16 per-row prefill kernel.

        Expands NSA per-request page table to dsv4's per-query layout and
        performs topk-select plus page-table gather in a single kernel.

        ``row_to_batch`` (optional ``(num_q,)`` int32) lets the caller pass the
        compact per-request ``page_table_size_1`` directly: the kernel then maps
        each score row to its page-table row in-kernel, skipping both the
        caller-side ``page_table_1[batch_idx_list]`` gather and the
        searchsorted + index_select per-query expansion here.

        NOTE(perf): expanding to per-query [B, P] costs B*P*4 bytes extra.
        Gated behind SGLANG_DSA_USE_DSV4_BF16_TOPK (default on).
        """
        from sglang.kernels.ops.attention.dsv4 import top_k_per_row_prefill_bf16

        assert logits.dim() == 2
        assert logits.dtype == torch.bfloat16
        device = logits.device
        num_q = logits.shape[0]
        page_indices = logits.new_full((num_q, topk), -1, dtype=torch.int32)
        if num_q == 0 or page_table_size_1.shape[0] == 0:
            return page_indices

        # row_starts / row_ends (per query). NSA passes ks as row_starts; the dsv4
        # kernel needs an explicit row_ends = row_starts + length.
        row_starts = (
            torch.zeros(num_q, dtype=torch.int32, device=device)
            if ks is None
            else ks.to(torch.int32)
        )
        row_ends = row_starts + seq_lens_topk.to(torch.int32)

        if row_to_batch is not None:
            assert row_to_batch.shape[0] == num_q
            assert (
                row_to_batch.shape[0] == 0
                or int(row_to_batch.max()) < page_table_size_1.shape[0]
            )
            row_to_batch = (
                row_to_batch.to(torch.int32)
                if row_to_batch.dtype != torch.int32
                else row_to_batch
            ).contiguous()
            page_table_per_query = page_table_size_1
        else:
            # Expand the per-request page table to per-query rows. Each query block bid
            # belongs to request r where cu_seqlens_q_topk[r] <= bid < cu_seqlens_q_topk[r+1],
            # mirroring topk_transform_prefill_kernel's cu_seqlens_q scan.
            q_ids = torch.arange(num_q, device=device)
            req_idx = torch.searchsorted(
                cu_seqlens_q_topk[1:].contiguous(), q_ids, right=True
            )
            valid_req = req_idx < page_table_size_1.shape[0]
            req_idx = req_idx.clamp_max(page_table_size_1.shape[0] - 1)
            row_ends = torch.where(valid_req, row_ends, row_starts)
            page_table_per_query = page_table_size_1.index_select(
                0, req_idx.to(torch.long)
            ).contiguous()
            row_to_batch = None

        # Use new_full(-1) so unfilled slots are safe when logits has fewer positions than topk.
        # page_size = 1 (NSA PAGED uses page_table_1); page_bits = 0 so the dsv4
        # built-in transform reduces to a plain gather, matching the fused kernel.
        top_k_per_row_prefill_bf16(
            logits,
            row_starts,
            row_ends,
            page_table_per_query,
            page_indices,
            1,
            None,
            row_to_batch,
        )
        return page_indices

    def topk_transform(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        topk: int,
        topk_transform_method: TopkTransformMethod,
        attn_metadata,
        cu_seqlens_q_topk: Optional[torch.Tensor] = None,
        topk_indices_offset: Optional[torch.Tensor] = None,
        row_starts: Optional[torch.Tensor] = None,
        batch_idx_list: Optional[List[int]] = None,
        force_unfused_topk: bool = False,
        packed_extend_topk: bool = False,
    ) -> torch.Tensor:
        # Only the PPU fused PAGED specialization consumes BF16 logits here.
        # Preserve the target's FP32 contract for the other legacy backends.
        sail_bf16_paged = (
            is_sail()
            and self.is_sgl_kernel()
            and envs.SGLANG_DSA_FUSE_TOPK.get()
            and not force_unfused_topk
            and topk_transform_method == TopkTransformMethod.PAGED
            and topk in (512, 2048)
            and envs.SGLANG_DSA_USE_DSV4_BF16_TOPK.get()
        )
        if not envs.SGLANG_DSA_FUSE_TOPK.get() or force_unfused_topk:
            _ds_gate = getattr(
                envs, "SGLANG_PPU_DSA_USE_DEEPSELECT_DECODE", None
            )
            if (
                _ds_gate is not None
                and _ds_gate.get()
                and _deepselect_available()
                and is_sail()
                and logits.dtype == torch.bfloat16
                and logits.dim() == 2
                and logits.stride(1) == 1
                and (logits.shape[0] <= 1 or logits.stride(0) % 8 == 0)
                and logits.data_ptr() % 16 == 0
                and lengths.dim() == 1
                and lengths.shape[0] == logits.shape[0]
            ):
                ds_out = _topk_transform_deep_select_seed(
                    logits, lengths, topk, row_starts
                )
                if ds_out is not None:
                    return ds_out
            return self.topk_func(logits, lengths, topk, row_starts=row_starts)

        # Decode-shaped PAGED top-k for the SGL backend (plain decode AND spec
        # verify / draft-extend, whose expanded rows match the same shape) routes
        # to the DeepSeek-V4 top-k v2 JIT kernel. It fuses top-k selection and the
        # page-table transform in one launch and consumes the indexer's own
        # page_size>=1 table directly, so no page_size=1 table is materialized.
        # Shared by DeepSeek-V3.2 and GLM DSA.
        # This is a deterministic dispatch on the work shape, not a best-effort
        # attempt: the fused-decode CUDA graph drops the page_size=1 table for
        # exactly this case (see dsa_drop_wide_page_table), so once the shape
        # matches we commit to v2 and never silently fall back to the legacy
        # page_size=1 path from here.
        if (
            self.should_use_topk_v2()
            and topk_transform_method == TopkTransformMethod.PAGED
            and row_starts is None
            and batch_idx_list is None
            and 0 < topk <= 2048
            and lengths.shape[0]
            == logits.shape[0]
            == attn_metadata.real_page_table.shape[0]
        ):
            if _can_use_ppu_bf16_paged_topk(
                logits, lengths, topk, attn_metadata, row_starts, batch_idx_list
            ):
                return _topk_transform_v2_paged_bf16(
                    logits, lengths, topk, attn_metadata
                )
            if is_sail() and logits.dtype == torch.bfloat16:
                logits = _sail_topk_fp32(logits)
            return _topk_transform_v2_paged(logits, lengths, topk, attn_metadata)

        # Extend-shaped RAGGED top-k for the SGL backend routes to the same v2
        # kernel through its ragged entry point: no page table (the columns are
        # already flattened-KV positions), no plan (prefill has enough rows that
        # the cluster path never applies), just a per-row window and an additive
        # output transform. `batch_idx_list` is not None only on the prefill-CP
        # path, whose `topk_indices_offset` is built from cu_seqlens_q rather
        # than the KV bases -- leave that one on the legacy kernel.
        if (
            self.should_use_topk_v2()
            and topk_transform_method == TopkTransformMethod.RAGGED
            and topk_indices_offset is not None
            and batch_idx_list is None
            and 0 < topk <= 2048
            and lengths.shape[0] == logits.shape[0] == topk_indices_offset.shape[0]
        ):
            return _topk_transform_v2_ragged(
                logits,
                lengths,
                topk,
                topk_indices_offset,
                row_starts,
                attn_metadata=attn_metadata,
            )

        # Packed PAGED extend (DSA prefill with a paged-KV prefill backend, e.g.
        # trtllm with an fp8 KV cache): exact in the default top-k mode, where the
        # legacy fused transform truncates the threshold bin. Unsupported shapes
        # fall back, not raise.
        # The row -> request map is `token_to_batch_idx` for a whole-forward call
        # and the chunk's own `batch_idx_list` when the indexer split the logits.
        # A prefill-CP (interleave) shard, whose rows are the rank's token shard,
        # takes the packed kernel only with `packed_extend_topk`; otherwise it
        # stays on legacy.
        if batch_idx_list is None:
            row_to_batch = attn_metadata.token_to_batch_idx
        elif isinstance(batch_idx_list, torch.Tensor):
            row_to_batch = batch_idx_list
        else:
            # A Python list selects requests, not rows: leave it on legacy.
            row_to_batch = None
        if (
            self.should_use_topk_v2()
            and topk_transform_method == TopkTransformMethod.PAGED
            and (packed_extend_topk or not attn_metadata.prefill_cp_sharded)
            and 0 < topk <= 2048
            and lengths.shape[0] == logits.shape[0]
            and logits.dtype == torch.float32
            and logits.stride(1) == 1
            and logits.stride(0) % 4 == 0
            and row_starts is not None
            and row_to_batch is not None
            and row_to_batch.shape[0] == logits.shape[0]
        ):
            return _topk_transform_v2_packed(
                logits,
                lengths,
                topk,
                attn_metadata,
                row_starts=row_starts,
                row_to_batch=row_to_batch,
            )

        # The legacy transforms below read attn_metadata.page_table_1 (page_size=1),
        # which is always present here: the fold only drops it for the decode case
        # dispatched to v2 above.
        assert attn_metadata.page_table_1 is not None

        if self.is_sgl_kernel():
            from sgl_kernel import (
                fast_topk_transform_fused,
                fast_topk_transform_ragged_fused,
            )

            if topk_transform_method == TopkTransformMethod.PAGED:
                # Materialize the [batch_idx_list]-expanded page table lazily:
                # the row_to_batch fast paths below consume the compact
                # per-request table and never read this expansion, so computing
                # it unconditionally here would keep paying the caller-side
                # gather (B*P*4 bytes) for nothing. Each branch below reads the
                # expansion at most once before returning.
                def _page_table_size_1():
                    return (
                        attn_metadata.page_table_1[batch_idx_list]
                        if batch_idx_list is not None
                        else attn_metadata.page_table_1
                    )

                # v2 paged keeps plain decode whenever its row/table contract
                # matches; this route serves the calls that fall through, e.g.
                # MTP rows whose count differs from real_page_table.
                if (
                    row_starts is None
                    and batch_idx_list is None
                    and logits.shape[0] < _DECODE_PAGED_MAX_ROWS
                ):
                    fused = _deepselect_decode_slots(
                        logits,
                        lengths,
                        topk,
                        _page_table_size_1(),
                        cu_seqlens_q_topk,
                    )
                    if fused is not None:
                        return fused
                # Route PAGED path through dsv4's bf16 topk kernel when gate is on
                # and logits are bf16; falls back to fast_topk_transform_fused otherwise.
                if sail_bf16_paged and logits.dtype == torch.bfloat16:
                    # DeepSelect (PPU wheel) for the decode / target-verify
                    # shape: this exit also runs during decode CUDA graph
                    # capture, and the wheel is graph-safe, so the captured
                    # graphs bake in the wheel kernel.
                    if (
                        envs.SGLANG_PPU_DSA_USE_DEEPSELECT_DECODE.get()
                        and _deepselect_available()
                        and row_starts is None
                        and batch_idx_list is None
                        and logits.dim() == 2
                        and logits.stride(1) == 1
                        and (logits.shape[0] <= 1 or logits.stride(0) % 8 == 0)
                        and logits.data_ptr() % 16 == 0
                    ):
                        ds_out = _topk_transform_deep_select_decode(
                            logits, lengths, topk, attn_metadata
                        )
                        if ds_out is not None:
                            return ds_out
                    if _can_use_ppu_bf16_paged_topk(
                        logits,
                        lengths,
                        topk,
                        attn_metadata,
                        row_starts,
                        batch_idx_list,
                    ):
                        return _topk_transform_v2_paged_bf16(
                            logits, lengths, topk, attn_metadata
                        )
                    # Prefer the in-kernel row mapping over materializing the
                    # per-query [num_q, num_pages] page-table expansion (twice:
                    # page_table_1[batch_idx_list] here plus the index_select
                    # inside the dsv4 helper): pass the compact per-request
                    # table plus a row -> request map instead.
                    row_to_batch = None
                    if isinstance(batch_idx_list, torch.Tensor):
                        row_to_batch = batch_idx_list
                    else:
                        token_to_batch = getattr(attn_metadata, "token_to_batch_idx", None)
                        if (
                            token_to_batch is not None
                            and token_to_batch.shape[0] >= logits.shape[0]
                        ):
                            row_to_batch = token_to_batch[: logits.shape[0]]
                    if row_to_batch is not None:
                        # DeepSelect (PPU wheel) for the extend shape; falls
                        # back to the dsv4 prefill kernel when the wheel is
                        # missing or the route is disabled.
                        if (
                            envs.SGLANG_PPU_DSA_USE_DEEPSELECT_EXTEND.get()
                            and _deepselect_available()
                            and lengths.dim() == 1
                            and lengths.shape[0]
                            == logits.shape[0]
                            == row_to_batch.shape[0]
                        ):
                            return _topk_transform_deep_select_extend(
                                logits,
                                lengths,
                                topk,
                                attn_metadata,
                                row_to_batch,
                            )
                        return self._topk_transform_dsv4_bf16(
                            logits=logits,
                            seq_lens_topk=lengths,
                            page_table_size_1=attn_metadata.page_table_1,
                            cu_seqlens_q_topk=cu_seqlens_q_topk,
                            topk=topk,
                            ks=row_starts,
                            row_to_batch=row_to_batch,
                        )
                    return self._topk_transform_dsv4_bf16(
                        logits=logits,
                        seq_lens_topk=lengths,
                        page_table_size_1=_page_table_size_1(),
                        cu_seqlens_q_topk=cu_seqlens_q_topk,
                        topk=topk,
                        ks=row_starts,
                    )
                return fast_topk_transform_fused(
                    score=logits,
                    lengths=lengths,
                    page_table_size_1=_page_table_size_1(),
                    cu_seqlens_q=cu_seqlens_q_topk,
                    topk=topk,
                    row_starts=row_starts,
                )
            if topk_transform_method == TopkTransformMethod.RAGGED:
                if topk_indices_offset is None:
                    raise RuntimeError(
                        "RAGGED topk_transform requires topk_indices_offset; "
                        "expected extend-without-speculative metadata."
                    )
                # fast_topk_transform_ragged_fused requires fp32 scores. An fp8 KV
                # store makes the indexer emit bf16 logits (it previously saw fp32
                # from the bf16 KV path), which fails inside sgl_kernel with
                # "expected scalar type Float but found BFloat16".
                # bf16 -> fp32 is value preserving, so the selected indices are
                # unchanged; this restores the pre-fp8 dtype instead of changing
                # the selection semantics.
                if is_sail() and logits.dtype == torch.bfloat16:
                    score = _sail_topk_fp32(logits)
                else:
                    score = logits if logits.dtype == torch.float32 else logits.float()
                return fast_topk_transform_ragged_fused(
                    score=score,
                    lengths=lengths,
                    topk_indices_offset=topk_indices_offset,
                    topk=topk,
                    row_starts=row_starts,
                )
            raise RuntimeError(f"Unsupported {topk_transform_method = }.")

        if self.is_flashinfer():
            import flashinfer

            if is_sail() and logits.dtype == torch.bfloat16:
                logits = _sail_topk_fp32(logits)
            if topk_transform_method == TopkTransformMethod.PAGED:
                row_to_batch, page_table_row_starts = _build_flashinfer_paged_args(
                    attn_metadata=attn_metadata,
                    row_starts=row_starts,
                    cu_seqlens_q_topk=cu_seqlens_q_topk,
                    batch_idx_list=batch_idx_list,
                    device=logits.device,
                    num_rows=logits.shape[0],
                )
                return flashinfer.top_k_page_table_transform(
                    logits.contiguous(),
                    attn_metadata.page_table_1.contiguous(),
                    lengths.contiguous(),
                    topk,
                    row_to_batch=row_to_batch,
                    deterministic=envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.get(),
                    tie_break=_flashinfer_tie_break_value(),
                    dsa_graph_safe=True,
                    row_starts=row_starts,
                    page_table_row_starts=page_table_row_starts,
                )
            if topk_transform_method == TopkTransformMethod.RAGGED:
                if topk_indices_offset is None:
                    raise RuntimeError(
                        "RAGGED topk_transform requires topk_indices_offset; "
                        "expected extend-without-speculative metadata."
                    )
                return flashinfer.top_k_ragged_transform(
                    logits.contiguous(),
                    topk_indices_offset.contiguous(),
                    lengths.contiguous(),
                    topk,
                    deterministic=envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.get(),
                    tie_break=_flashinfer_tie_break_value(),
                    dsa_graph_safe=True,
                    row_starts=row_starts,
                )
            raise RuntimeError(f"Unsupported {topk_transform_method = }.")

        raise RuntimeError(f"Unsupported {self = } for SGLANG_DSA_FUSE_TOPK.")


def _deepselect_decode_skip_reason(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    page_table_size_1: torch.Tensor,
    cu_seqlens_q_topk: Optional[torch.Tensor],
) -> Optional[str]:
    """Return why the decode fusion cannot serve this call, else None."""
    from sglang.kernels.ops.attention.dsa.deep_select import MAX_TOPK

    if not is_sail():
        return "not a PPU(sail) device"
    if logits.dim() != 2:
        return f"logits rank {logits.dim()} != 2"
    if logits.dtype != torch.bfloat16:
        return f"logits dtype {logits.dtype} != bfloat16"
    if not 0 < topk <= MAX_TOPK:
        return f"topk {topk} outside the deep select contract (1..{MAX_TOPK})"
    rows = logits.shape[0]
    if rows == 0 or lengths.shape[0] != rows:
        return "row count mismatch between logits and lengths"
    if cu_seqlens_q_topk is not None:
        # The gather reads page_table_size_1[req_idx[row]] unconditionally, so a
        # metadata mismatch must be caught here instead of on device.
        if cu_seqlens_q_topk.numel() - 1 > page_table_size_1.shape[0]:
            return "more request owners than page-table rows"
    elif page_table_size_1.shape[0] != rows:
        return "one-shot rows need a per-row page table"
    return None


def _deepselect_decode_slots(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    page_table_size_1: torch.Tensor,
    cu_seqlens_q_topk: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """Decode-shaped PAGED top-k served by the DeepSelect wheel.

    Skips the per-query ``index_select`` expansion of the page_size=1 table:
    the wheel selects the columns and one Triton launch gathers the slots by
    request. Returns None when the switch is off or a precondition is unmet,
    leaving the caller on the dsv4 fused path.
    """
    if not envs.SGLANG_DSA_DEEPSELECT_DECODE.get():
        return None
    reason = _deepselect_decode_skip_reason(
        logits, lengths, topk, page_table_size_1, cu_seqlens_q_topk
    )
    if reason is not None:
        if reason not in _DEEPSELECT_LOGGED:
            _DEEPSELECT_LOGGED.add(reason)
            logger.warning("SGLANG_DSA_DEEPSELECT_DECODE is on but skipped: %s", reason)
        return None

    rows = logits.shape[0]
    if cu_seqlens_q_topk is None:
        req_idx = torch.arange(rows, device=logits.device, dtype=torch.int32)
    else:
        q_ids = torch.arange(rows, device=logits.device)
        req_idx = torch.searchsorted(
            cu_seqlens_q_topk[1:].contiguous(), q_ids, right=True
        ).to(torch.int32)

    from sglang.kernels.ops.attention.dsa.deep_select import (
        topk_transform_paged_slots,
    )

    out = topk_transform_paged_slots(logits, lengths, topk, page_table_size_1, req_idx)
    if out is None:
        reason = "wheel rejected the score layout"
        if reason not in _DEEPSELECT_LOGGED:
            _DEEPSELECT_LOGGED.add(reason)
            logger.warning("SGLANG_DSA_DEEPSELECT_DECODE is on but skipped: %s", reason)
        return None
    if _DEEPSELECT_DECODE_HIT not in _DEEPSELECT_LOGGED:
        _DEEPSELECT_LOGGED.add(_DEEPSELECT_DECODE_HIT)
        logger.info(
            "DSA PAGED decode top-k served by PPU deep_select "
            "(rows=%d cols=%d topk=%d)",
            rows,
            logits.shape[1],
            topk,
        )
    return out


def _topk_unfused(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor] = None,
    topk_op: Callable[..., Tuple[torch.Tensor, torch.Tensor]] = torch.topk,
    topk_op_kwargs: Optional[Dict[str, object]] = None,
) -> torch.Tensor:
    batch_size, max_score_len = score.shape
    topk_indices = score.new_full((batch_size, topk), -1, dtype=torch.int32)
    if batch_size == 0 or topk == 0 or max_score_len == 0:
        return topk_indices

    if row_starts is None:
        row_starts = torch.zeros_like(lengths, dtype=torch.int32, device=score.device)
    else:
        row_starts = row_starts.to(dtype=torch.int32, device=score.device)
    lengths = lengths.to(dtype=torch.int32, device=score.device)

    col_indices = torch.arange(max_score_len, dtype=torch.int32, device=score.device)
    col_indices = col_indices.unsqueeze(0)
    row_starts_unsqueezed = row_starts.unsqueeze(1)
    row_ends_unsqueezed = (row_starts + lengths).unsqueeze(1)
    valid_mask = (col_indices >= row_starts_unsqueezed) & (
        col_indices < row_ends_unsqueezed
    )

    masked_logits = score.masked_fill(~valid_mask, float("-inf"))
    valid_topk = min(topk, max_score_len)
    topk_kwargs = topk_op_kwargs or {}
    topk_scores, topk_col_indices = topk_op(masked_logits, valid_topk, **topk_kwargs)
    topk_local_indices = topk_col_indices.to(torch.int32) - row_starts_unsqueezed
    topk_local_indices = topk_local_indices.masked_fill(
        topk_scores == float("-inf"), -1
    )
    topk_indices[:, :valid_topk] = topk_local_indices

    return topk_indices


def _can_use_ppu_bf16_paged_topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    attn_metadata,
    row_starts: Optional[torch.Tensor],
    batch_idx_list: Optional[List[int]],
) -> bool:
    if (
        not is_sail()
        or not envs.SGLANG_PPU_DSA_PAGED_TOPK_BF16.get()
        or logits.dtype != torch.bfloat16
        or logits.dim() != 2
        or row_starts is not None
        or batch_idx_list is not None
        or not (0 < topk <= 2048)
        or attn_metadata is None
    ):
        return False
    page_table = getattr(attn_metadata, "real_page_table", None)
    page_size = getattr(attn_metadata, "page_size", 0)
    if (
        page_table is None
        or page_table.dim() != 2
        or page_table.dtype != torch.int32
        or page_table.stride(1) != 1
        or not isinstance(page_size, int)
        or page_size <= 0
        or (page_size & (page_size - 1)) != 0
        or lengths.dim() != 1
        or lengths.dtype != torch.int32
        or not lengths.is_contiguous()
        or lengths.shape[0] != logits.shape[0]
        or page_table.shape[0] != logits.shape[0]
    ):
        return False
    return (
        logits.stride(1) == 1
        and (logits.shape[0] <= 1 or logits.stride(0) % 8 == 0)
        and logits.data_ptr() % 16 == 0
    )


logger = logging.getLogger(__name__)

_DEEPSELECT_AVAILABLE: Optional[bool] = None


def _deepselect_available() -> bool:
    """The PPU deep_select wheel is an optional deployment dependency; probe
    once and fall back to the dsv4 prefill kernel when it is not installed."""
    global _DEEPSELECT_AVAILABLE
    if _DEEPSELECT_AVAILABLE is None:
        try:
            import deep_select  # noqa: F401

            _DEEPSELECT_AVAILABLE = True
        except ImportError:
            _DEEPSELECT_AVAILABLE = False
            logger.info(
                "deep_select wheel not installed; PAGED-extend top-k stays on "
                "the dsv4 prefill kernel"
            )
    return _DEEPSELECT_AVAILABLE


@functools.cache
def _emits_bf16_logits(fn: object) -> bool:
    """Whether this DeepGEMM build accepts the optional logits_dtype keyword."""
    try:
        return "logits_dtype" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return "logits_dtype" in (getattr(fn, "__doc__", "") or "")


def kpool_bf16_scoring_supported(fn: object) -> bool:
    """Probe BF16 output support without calling the scoring kernel."""
    return _emits_bf16_logits(fn)


def kpool_deepselect_will_serve(
    rows: int,
    cols: int,
    group_topk: int,
    *,
    logits_dtype: torch.dtype = torch.float32,
) -> bool:
    """Host-side prediction used to request BF16 scores from DeepGEMM."""
    if not envs.SGLANG_PPU_DSA_USE_DEEPSELECT_EXTEND.get() or not is_sail():
        return False
    if not _deepselect_available():
        return False
    if logits_dtype not in (torch.float32, torch.bfloat16):
        return False

    from sglang.kernels.ops.attention.dsa.deep_select import (
        KPOOL_SUPPORTED_GROUP_TOPK,
        kpool_group_topk_shape_reason,
    )

    if group_topk not in KPOOL_SUPPORTED_GROUP_TOPK:
        return False
    return kpool_group_topk_shape_reason(rows, cols, group_topk) is None


def _deepselect_kpool_skip_reason(
    logits: torch.Tensor, group_topk: int
) -> Optional[str]:
    from sglang.kernels.ops.attention.dsa.deep_select import (
        kpool_group_topk_shape_reason,
    )

    if not is_sail():
        return "not a PPU(sail) device"
    if logits.dim() != 2:
        return f"kpool logits rank {logits.dim()} != 2"
    if logits.dtype not in (torch.float32, torch.bfloat16):
        return f"kpool logits dtype {logits.dtype} is neither float32 nor bfloat16"
    return kpool_group_topk_shape_reason(
        logits.shape[0], logits.shape[1], group_topk
    )


def deepselect_kpool_group_ids(
    logits: torch.Tensor,
    group_lengths: torch.Tensor,
    group_topk: int,
    row_starts: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Return window-relative pool ids, or None to retain the incumbent route."""
    # EXTEND defaults on in this tree; non-PPU callers must remain completely
    # silent and retain their existing backend rather than logging a gate miss.
    if not envs.SGLANG_PPU_DSA_USE_DEEPSELECT_EXTEND.get() or not is_sail():
        return None

    reason = _deepselect_kpool_skip_reason(logits, group_topk)
    if reason is None and not _deepselect_available():
        reason = "the deep_select wheel is not importable on this device"
    if reason is not None:
        if reason not in _DEEPSELECT_LOGGED:
            _DEEPSELECT_LOGGED.add(reason)
            logger.warning(
                "SGLANG_PPU_DSA_USE_DEEPSELECT_EXTEND is on but kpool was "
                "skipped: %s",
                reason,
            )
        return None

    from sglang.kernels.ops.attention.dsa.deep_select import topk_kpool_groups

    try:
        group_ids = topk_kpool_groups(
            logits, group_lengths, group_topk, row_starts=row_starts
        )
    except ImportError:
        reason = "the deep_select wheel is not importable on this device"
        if reason not in _DEEPSELECT_LOGGED:
            _DEEPSELECT_LOGGED.add(reason)
            logger.warning("DeepSelect kpool selection skipped: %s", reason)
        return None

    if _DEEPSELECT_KPOOL_HIT not in _DEEPSELECT_LOGGED:
        _DEEPSELECT_LOGGED.add(_DEEPSELECT_KPOOL_HIT)
        logger.info(
            "DSA kpool top-k served by PPU deep_select "
            "(rows=%d cols=%d group_topk=%d logits=%s)",
            logits.shape[0],
            logits.shape[1],
            group_topk,
            logits.dtype,
        )
    return group_ids


def _topk_transform_deep_select_extend(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    attn_metadata,
    row_to_batch: torch.Tensor,
) -> torch.Tensor:
    """DeepSelect top-k for PAGED extends (PPU wheel).

    Reuses the ragged DeepSelect wrapper with zero offsets to select raw window
    positions -- compressed fp4 rows start at column 0 -- then maps them through
    the compact ``page_table_1`` via ``row_to_batch``: a [rows, topk] gather
    instead of any [num_q, num_pages] materialization. Measured 3.8x faster
    than the dsv4 prefill kernel at long-context shapes.
    """
    from sglang.kernels.ops.attention.dsa.deep_select import topk_transform_ragged

    num_rows = logits.shape[0]
    if num_rows == 0:
        return logits.new_empty((0, topk), dtype=torch.int32)
    zero_offsets = torch.zeros(num_rows, dtype=torch.int32, device=logits.device)
    indices = topk_transform_ragged(
        logits,
        lengths,
        topk,
        zero_offsets,
        None,
    )
    row_to_batch = (
        row_to_batch.to(torch.int32) if row_to_batch.dtype != torch.int32 else row_to_batch
    ).contiguous()
    safe = indices.clamp(min=0).to(torch.long)
    batch_rows = row_to_batch.to(torch.long).unsqueeze(1).expand(-1, topk)
    phys = attn_metadata.page_table_1[batch_rows, safe].to(torch.int32)
    return torch.where(indices >= 0, phys, torch.full_like(phys, -1))


def _topk_transform_deep_select_decode(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    attn_metadata,
) -> Optional[torch.Tensor]:
    """DeepSelect top-k for the decode / target-verify PAGED shape (PPU wheel).

    Rows match ``real_page_table`` rows one-to-one here and windows start at
    column 0, so selection reuses the ragged DeepSelect wrapper with zero
    offsets and the page transform is a [rows, topk] gather plus shift-or
    against the compact per-row table. The wheel is CUDA-graph safe, so this
    also bakes into the decode graphs at capture time. Measured 3x faster
    than the v2 paged bf16 kernel at long-context verify shapes.

    Returns None on shapes the wheel cannot cover (degenerate warmup page
    tables); the caller then keeps the v2 paged kernel.
    """
    from sglang.kernels.ops.attention.dsa.deep_select import topk_transform_ragged

    num_rows = logits.shape[0]
    if num_rows == 0:
        return logits.new_empty((0, topk), dtype=torch.int32)
    pt = attn_metadata.real_page_table
    page_size = attn_metadata.page_size
    if (
        not isinstance(page_size, int)
        or page_size <= 0
        or (page_size & (page_size - 1)) != 0
        or pt.shape[0] != num_rows
        or pt.shape[1] < 1
    ):
        return None
    zero_offsets = torch.zeros(num_rows, dtype=torch.int32, device=logits.device)
    indices = topk_transform_ragged(
        logits,
        lengths,
        topk,
        zero_offsets,
        None,
    )
    bits = page_size.bit_length() - 1
    safe = indices.clamp(min=0).to(torch.long)
    pages = pt.gather(1, safe >> bits).to(torch.int64)
    phys = (pages << bits | (safe & (page_size - 1))).to(torch.int32)
    return torch.where(indices >= 0, phys, torch.full_like(phys, -1))


def _topk_transform_deep_select_seed(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    row_starts: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """DeepSelect for the PD IndexShare draft-extend seed top-k (PPU wheel).

    The seed path runs with force_unfused_topk (fused top-k is disabled for
    PD prefill draft extend), which on PPU paid a bf16->fp32 cast plus the
    unfused FastTopK kernel (~190ms per 32k chunk). DeepSelect selects bf16
    natively and its ragged wrapper with row_starts returns the same contract
    as fast_topk: row-local positions, -1 padded.
    """
    try:
        from sglang.kernels.ops.attention.dsa.deep_select import topk_transform_ragged
    except ImportError:
        return None

    num_rows = logits.shape[0]
    if num_rows == 0:
        return logits.new_empty((0, topk), dtype=torch.int32)
    zero = torch.zeros(num_rows, dtype=torch.int32, device=logits.device)
    return topk_transform_ragged(
        logits,
        lengths,
        topk,
        zero,
        row_starts,
    )


def _topk_transform_v2_paged_bf16(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    attn_metadata,
) -> torch.Tensor:
    """Native BF16 paged top-k directly over compact ``real_page_table`` on PPU.

    Avoids expanding the wide ``page_table_1`` per query and avoids casting BF16
    logits to FP32. Produces ``(num_rows, topk)`` int32 physical KV slots padded
    with ``-1``.
    """
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged_v2_bf16

    num_rows = logits.shape[0]
    out = logits.new_empty((num_rows, topk), dtype=torch.int32)
    if num_rows == 0:
        return out
    topk_transform_paged_v2_bf16(
        logits,
        lengths,
        attn_metadata.real_page_table,
        out,
        attn_metadata.page_size,
    )
    return out


def _topk_transform_v2_paged(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    attn_metadata,
) -> torch.Tensor:
    """Fused top-k + page-table transform via the DeepSeek-V4 v2 JIT kernel.

    Returns the transformed page indices ``(num_rows, topk)`` int32 (physical
    page_size=1 KV slots, ``-1`` padded) -- identical in meaning to
    ``fast_topk_transform_fused`` / ``flashinfer.top_k_page_table_transform``.
    The kernel selects, per row, the top-k of ``logits[row, :lengths[row]]`` and
    maps each selected position ``p`` through the page table as
    ``real_page_table[row, p // page_size] * page_size + (p % page_size)``. Feeding
    it the indexer's compact ``real_page_table`` (page_size = pool page size,
    typically 64) yields the same physical slots as gathering the page_size=1
    table, without materializing that wide table.

    For DSA extend's packed batch-global scores see
    :func:`_topk_transform_v2_packed`.

    This is a committed contract, not a best-effort path: ``topk_transform`` routes
    here only for the decode-shaped PAGED case, and the fused-decode CUDA graph
    drops the page_size=1 table for exactly this case (see
    ``dsa_drop_wide_page_table``). The preconditions below are therefore
    invariants the caller must uphold -- they assert (raise) on violation rather
    than fall back to the slow legacy path (which may not even have a page_size=1
    table to fall back to) or silently paper over bad input (padding, recomputing
    the plan) at the cost of the performance this path exists to deliver.

    ``lengths`` entries must be NON-NEGATIVE: the kernel reads them as
    ``uint32_t``, so a negative row length (DP-padded / idle-companion rows)
    reinterprets as ~4e9 tokens and illegal-addresses. Metadata producers clamp
    padded rows to 0 (see ``fused_dsa_draft_extend_metadata`` /
    ``seqlens_expand_kernel``); 0 takes the trivial all-(-1) output path.
    """
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged_v2

    num_rows = logits.shape[0]

    # The indexer (DeepGEMM) emits fp32 scores with unit row stride and a 16B-aligned
    # row stride (a multiple of 4), which is exactly the kernel's ABI (it checks
    # score_stride % 4 == 0 with strides {S, 1}). This holds even though the scores
    # may be a padded view (stride(0) > width, so not `is_contiguous()`); assert the
    # real requirement rather than force a contiguous copy of the wide score buffer.
    assert (
        logits.dtype == torch.float32
        and logits.stride(1) == 1
        and logits.stride(0) % 4 == 0
    ), (
        f"v2 top-k expects fp32 scores with unit row stride and 16B-aligned score_stride, got {logits.dtype=} {logits.stride()=}"
    )
    assert 0 < topk <= 2048, f"v2 top-k supports 0 < topk <= 2048, got {topk=}"

    page_table = attn_metadata.real_page_table

    # The plan is preprocessed once per forward (DSAMetadata.topk_v2_plan,
    # refreshed in-place under CUDA graph) and reused across layers. A missing or
    # mismatched plan means the caller skipped that preprocessing -- fail loudly
    # rather than silently recompute it per layer.
    plan = attn_metadata.topk_v2_plan
    assert plan is not None and plan.shape[0] == num_rows + 1, (
        "topk_v2_plan must be preprocessed per forward (see DSAMetadata.topk_v2_plan)"
    )

    page_size = attn_metadata.page_size
    out = logits.new_empty((num_rows, topk), dtype=torch.int32)
    topk_transform_paged_v2(logits, lengths, page_table, out, page_size, plan)
    return out


def _topk_transform_v2_packed(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    attn_metadata,
    row_starts: torch.Tensor,
    row_to_batch: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused packed-row top-k + page-table transform (DSA extend prefill).

    Same output contract as :func:`_topk_transform_v2_paged` -- ``(num_rows,
    topk)`` int32 physical KV slots, ``-1`` padded -- but the scores are packed:
    row ``i`` owns the window at ``row_starts[i]`` of one batch-global buffer and
    maps through page-table row ``row_to_batch[i]`` (prefill expands one request
    into many query-token rows). Selected indices stay row-local.

    Being a prefill-only path it dispatches per row inside the kernel, so unlike
    the paged entry point it needs no ``topk_v2_plan``.

    NOTE: ``logits`` is MODIFIED IN PLACE (the <= 3 columns ahead of each window
    are masked); the caller must not reuse it. ``lengths`` must be NON-NEGATIVE,
    for the same reason as in :func:`_topk_transform_v2_paged`.
    """
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_packed_v2

    num_rows = logits.shape[0]
    assert (
        logits.dtype == torch.float32
        and logits.stride(1) == 1
        and logits.stride(0) % 4 == 0
    ), (
        f"v2 top-k expects fp32 scores with unit row stride and 16B-aligned score_stride, got {logits.dtype=} {logits.stride()=}"
    )
    assert 0 < topk <= 2048, f"v2 top-k supports 0 < topk <= 2048, got {topk=}"

    out = logits.new_empty((num_rows, topk), dtype=torch.int32)
    topk_transform_packed_v2(
        logits,
        lengths,
        attn_metadata.real_page_table,
        out,
        attn_metadata.page_size,
        row_starts=row_starts.to(torch.int32),
        row_to_batch=(None if row_to_batch is None else row_to_batch.to(torch.int32)),
    )
    return out


def _topk_transform_v2_ragged(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    topk_indices_offset: torch.Tensor,
    row_starts: Optional[torch.Tensor],
    *,
    attn_metadata=None,
) -> torch.Tensor:
    """Fused ragged top-k via the DeepSeek-V4 v2 JIT kernel.

    ``logits`` is written in place: the kernel reads from a 16-byte-aligned base
    and masks the <= 3 columns that pulls in ahead of the window. Those columns
    belong to a preceding request of the same row, and the score buffer is dead
    after the top-k (see ``DSAIndexer._get_topk_ragged``).

    Preconditions match the paged helper: fp32 scores with unit row stride and a
    16B-aligned row stride (DeepGEMM's contiguous-KV output satisfies this by
    construction), int32 non-negative lengths, and ``0 < topk <= 2048``.
    """
    if is_sail() and logits.dtype == torch.bfloat16:
        from sglang.kernels.ops.attention.dsa.deep_select import (
            topk_transform_ragged,
        )

        if attn_metadata is not None:
            seq_lens_cpu = attn_metadata.indexer_seq_lens_cpu
            if seq_lens_cpu is not None and seq_lens_cpu.numel() > 0:
                # Ragged K concatenates requests; a single request starts at zero.
                # CPU lengths also bound the packed width without a GPU sync.
                return topk_transform_ragged(
                    logits,
                    lengths,
                    topk,
                    topk_indices_offset,
                    None if seq_lens_cpu.numel() == 1 else row_starts,
                    max_seq_len=int(seq_lens_cpu.max()),
                )

        return topk_transform_ragged(
            logits, lengths, topk, topk_indices_offset, row_starts
        )

    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2

    out = logits.new_empty((logits.shape[0], topk), dtype=torch.int32)
    topk_transform_ragged_v2(
        logits,
        lengths,
        out_offsets=topk_indices_offset,
        out_indices=out,
        row_starts=row_starts,
    )
    return out


def _build_flashinfer_paged_args(
    attn_metadata,
    row_starts: Optional[torch.Tensor],
    cu_seqlens_q_topk: Optional[torch.Tensor],
    batch_idx_list: Optional[List[int]],
    device: torch.device,
    num_rows: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    row_to_batch = (
        torch.as_tensor(batch_idx_list, dtype=torch.int32, device=device)
        if batch_idx_list is not None
        else None
    )

    # Both dynamic mappings contain one entry per logit row. Supplying the known
    # size avoids synchronizing CUDA to infer the sum of the repeat counts.
    if (
        row_to_batch is not None
        and cu_seqlens_q_topk is not None
        and row_to_batch.shape[0] != num_rows
    ):
        q_lens = (cu_seqlens_q_topk[1:] - cu_seqlens_q_topk[:-1]).to(
            dtype=torch.int32, device=device
        )
        row_to_batch = torch.repeat_interleave(
            row_to_batch, q_lens, output_size=num_rows
        )

    if row_to_batch is None and cu_seqlens_q_topk is not None:
        # Decode-like case (one query row per batch) does not need an explicit mapping.
        # Avoid dynamic tensor construction in this branch to keep CUDA graph capture safe.
        num_batches = cu_seqlens_q_topk.shape[0] - 1
        if not (row_starts is None and num_rows == num_batches):
            q_lens = (cu_seqlens_q_topk[1:] - cu_seqlens_q_topk[:-1]).to(
                dtype=torch.int32, device=device
            )
            row_to_batch = torch.repeat_interleave(
                torch.arange(q_lens.shape[0], dtype=torch.int32, device=device),
                q_lens,
                output_size=num_rows,
            )

    if row_starts is not None and row_to_batch is None:
        raise RuntimeError(
            "PAGED topk_transform with row_starts requires cu_seqlens_q metadata."
        )

    page_table_row_starts = row_starts
    if page_table_row_starts is not None and row_to_batch is not None:
        page_table_row_starts = (
            page_table_row_starts - attn_metadata.cu_seqlens_k[:-1][row_to_batch]
        )

    return row_to_batch, page_table_row_starts


def _flashinfer_tie_break_value() -> int:
    mode = envs.SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK.get()
    if mode is None:
        return 0
    mode = mode.lower()
    if mode not in _FLASHINFER_TIE_BREAK_VALUES:
        raise RuntimeError(
            "SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK must be one of "
            f"{tuple(_FLASHINFER_TIE_BREAK_VALUES)} or unset, got {mode!r}."
        )
    return _FLASHINFER_TIE_BREAK_VALUES[mode]
