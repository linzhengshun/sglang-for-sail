from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.pool_host.group import HostPoolGroup

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)


class HiSparseHiCache:
    def __init__(
        self,
        *,
        host_pool_group: HostPoolGroup,
        req_to_token_pool: ReqToTokenPool,
        req_to_host_pool: torch.Tensor,
        req_to_host_pool_allocated_len: torch.Tensor,
    ) -> None:
        self.host_pool_group = host_pool_group
        self.mem_pool_host = host_pool_group.get_pool(PoolName.KV)
        self.req_to_token_pool = req_to_token_pool
        self.req_to_host_pool = req_to_host_pool
        self.req_to_host_pool_allocated_len = req_to_host_pool_allocated_len
        self.tree_cache: Optional[UnifiedRadixCache] = None
        self._owned_start: dict[int, int] = {}
        self._host_locks: dict[int, tuple[object, object]] = {}

    def bind(self, tree_cache: UnifiedRadixCache) -> None:
        assert self.tree_cache is None
        self.tree_cache = tree_cache
        tree_cache.hisparse_host_only_checkpoint = True
        logger.info(
            "HiSparse and HiCache share host pool group=%d KV pool=%d",
            id(self.host_pool_group),
            id(self.mem_pool_host),
        )

    def _tree(self) -> UnifiedRadixCache:
        assert self.tree_cache is not None
        return self.tree_cache

    def borrow_prefix(self, req: Req, *, host_node: object, prefix_len: int) -> None:
        assert prefix_len % self.mem_pool_host.page_size == 0
        req_pool_idx = req.kv.req_pool_idx
        assert req_pool_idx not in self._owned_start
        self._owned_start[req_pool_idx] = prefix_len
        if prefix_len == 0:
            return
        tree = self._tree()
        host_indices = tree.path_host_indices(
            host_node, extra_key=req.extra_key
        )
        assert len(host_indices) == prefix_len, (len(host_indices), prefix_len)
        self.req_to_host_pool[req_pool_idx, :prefix_len] = host_indices.to(
            device=self.req_to_host_pool.device, non_blocking=True
        )
        self.req_to_host_pool_allocated_len[req_pool_idx] = prefix_len
        receipt = tree.inc_host_lock_ref(host_node).to_dec_params()
        self._host_locks[req_pool_idx] = (host_node, receipt)

    def alloc_paged_token_slots(
        self, req_pool_idx: int, *, start_pos: int, num_tokens: int
    ) -> torch.Tensor:
        assert start_pos >= self._owned_start.get(req_pool_idx, 0)
        self._owned_start.setdefault(req_pool_idx, start_pos)
        return self.mem_pool_host.alloc_paged_token_slots(
            self.req_to_host_pool,
            self.req_to_host_pool_allocated_len,
            req_pool_idx,
            start_pos,
            num_tokens,
            reclaim=self._reclaim_host,
        )

    def _reclaim_host(self, num_tokens: int) -> None:
        self._tree().evict_host(num_tokens)

    def restore_prefix(self, req: Req) -> None:
        prefix_len = req.kv.pd_decode_prefix_len
        if prefix_len == 0:
            return
        assert req.kv.req_pool_idx in self._host_locks
        logger.info(
            "HiSparse restoring HiCache host prefix: rid=%s tokens=%d",
            req.rid,
            prefix_len,
        )
        host_indices = self.req_to_host_pool[req.kv.req_pool_idx, :prefix_len]
        device_indices = self.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, :prefix_len
        ].to(dtype=torch.int64)
        self._transfer_draft_and_indexer(
            host_indices=host_indices,
            device_indices=device_indices,
            load=True,
        )

    def finish(
        self, req: Req, *, cache: bool, backed_up_len: Optional[int] = None
    ) -> None:
        req_pool_idx = req.kv.req_pool_idx
        owned_start = self._owned_start.pop(req_pool_idx, None)
        if owned_start is None:
            return
        allocated_len = int(self.req_to_host_pool_allocated_len[req_pool_idx])
        try:
            if cache:
                self._checkpoint(
                    req,
                    owned_start=owned_start,
                    allocated_len=allocated_len,
                    backed_up_len=backed_up_len,
                )
            else:
                self._free_owned(req_pool_idx, owned_start, allocated_len)
        finally:
            lock = self._host_locks.pop(req_pool_idx, None)
            if lock is not None:
                self._tree().dec_host_lock_ref(*lock)
            req.kv.cache_protected_len = 0
            req.kv.cache_inserted_len = 0
            req.skip_radix_cache_insert = True

    def _checkpoint(
        self,
        req: Req,
        *,
        owned_start: int,
        allocated_len: int,
        backed_up_len: Optional[int] = None,
    ) -> None:
        req.refresh_fill_ids()
        req_pool_idx = req.kv.req_pool_idx
        tree = self._tree()
        max_len = (
            allocated_len
            if backed_up_len is None
            else min(allocated_len, backed_up_len)
        )
        key = tree.hisparse_host_key(req, max_len=max_len)
        cache_len = len(key)
        assert cache_len <= allocated_len
        if cache_len > owned_start:
            host_indices = self.req_to_host_pool[
                req_pool_idx, owned_start:cache_len
            ]
            device_indices = self.req_to_token_pool.req_to_token[
                req_pool_idx, owned_start:cache_len
            ].to(dtype=torch.int64)
            self._transfer_draft_and_indexer(
                host_indices=host_indices,
                device_indices=device_indices,
                load=False,
            )
        host_indices = self.req_to_host_pool[req_pool_idx, :cache_len]
        result = tree.checkpoint_hisparse_host(req, host_indices=host_indices, key=key)
        if result.host_insert_dropped:
            self._free_owned(req_pool_idx, owned_start, allocated_len)
            return
        duplicate_end = min(result.prefix_len, cache_len)
        if duplicate_end > owned_start:
            self._free_owned(req_pool_idx, owned_start, duplicate_end)
        if allocated_len > cache_len:
            self._free_owned(req_pool_idx, max(owned_start, cache_len), allocated_len)

    def _free_owned(self, req_pool_idx: int, start: int, end: int) -> None:
        if end <= start:
            return
        indices = self.req_to_host_pool[req_pool_idx, start:end]
        indices = indices[indices >= 0]
        if indices.numel() > 0:
            self.mem_pool_host.free(indices)

    def _transfer_draft_and_indexer(
        self,
        *,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        load: bool,
    ) -> None:
        if host_indices.numel() == 0:
            return
        assert host_indices.numel() % self.mem_pool_host.page_size == 0
        entry = self.host_pool_group.anchor_entry
        for draft_id in range(len(entry.packed_draft_device_pools)):
            if load:
                entry.host_pool.load_draft_to_device(
                    entry.packed_draft_device_pools[draft_id],
                    host_indices,
                    device_indices,
                    draft_id,
                    io_backend="kernel",
                )
            else:
                entry.host_pool.backup_draft_from_device(
                    host_indices, device_indices, draft_id, io_backend="kernel"
                )
        indexer_entry = self.host_pool_group.entry_map.get(PoolName.INDEXER)
        if indexer_entry is None:
            return
        indexer = indexer_entry.host_pool
        target = indexer_entry.device_pool
        if load:
            target_layers = getattr(indexer, "_live_target_layers", None)
            if target_layers is None:
                target_layers = range(target.layer_num)
            for layer_id in target_layers:
                indexer.load_to_device_per_layer(
                    target,
                    host_indices,
                    device_indices,
                    layer_id,
                    io_backend="kernel",
                )
            draft_pools = indexer_entry.packed_draft_device_pools
            draft_layer_ids = getattr(indexer, "_draft_device_layer_ids", None)
            if draft_layer_ids is not None:
                for draft, draft_layer_id in zip(draft_pools, draft_layer_ids):
                    indexer.load_to_device_per_layer(
                        draft,
                        host_indices,
                        device_indices,
                        draft_layer_id,
                        io_backend="kernel",
                        is_draft=True,
                    )
            else:
                base_layer = getattr(indexer, "end_layer", target.layer_num)
                for draft_id, draft in enumerate(draft_pools):
                    indexer.load_to_device_per_layer(
                        draft,
                        host_indices,
                        device_indices,
                        base_layer + draft_id,
                        io_backend="kernel",
                        is_draft=True,
                    )
        else:
            indexer.backup_from_device_all_layer(
                target, host_indices, device_indices, io_backend="kernel"
            )
