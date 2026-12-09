import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.base_prefix_cache import InsertResult
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hisparse_hicache import HiSparseHiCache
from sglang.srt.mem_cache.pool_host.group import HostPoolGroup, PoolEntry
from sglang.srt.mem_cache.pool_host.hisparse import HiSparseHostPoolMixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TrackingHostPool(HiSparseHostPoolMixin):
    def __init__(self, *, with_draft):
        self.page_size = 2
        self.size = self.logical_size = 16
        self.layout = "layer_first"
        self.device = "cpu"
        self.can_use_write_back_jit = False
        self.slot_used = {12, 13}
        self.free_pages = [0, 1, 2, 3, 4, 7]
        self.free_calls = []
        self.draft_data = torch.arange(16, dtype=torch.int64) + 1000 if with_draft else None

    def alloc_page(self, num_pages):
        if len(self.free_pages) < num_pages:
            return None
        pages = self.free_pages[:num_pages]
        self.free_pages = self.free_pages[num_pages:]
        indices = (torch.tensor(pages).unsqueeze(1) * self.page_size
                   + torch.arange(self.page_size)).flatten()
        self.slot_used.update(indices.tolist())
        return indices

    def free(self, indices):
        values = indices.cpu().tolist()
        assert all(index in self.slot_used for index in values)
        self.slot_used.difference_update(values)
        self.free_calls.append(values)

    def load_draft_to_device(
        self, device_pool, host_indices, device_indices, draft_id, *, io_backend
    ):
        device_pool.data[device_indices] = self.draft_data[host_indices]

    def backup_draft_from_device(
        self, host_indices, device_indices, draft_id, *, io_backend
    ):
        self.draft_data[host_indices] = self._draft.data[device_indices]

    def _set_draft(self, draft):
        self._draft = draft


class TrackingIndexer:
    can_use_write_back_jit = False

    def __init__(self):
        self.host_data = torch.arange(16, dtype=torch.int64) + 2000
        self.device_pool = SimpleNamespace(layer_num=1, data=torch.zeros(128, dtype=torch.int64))
        self.mtp_draft_device_pools = ()

    def load_to_device_per_layer(
        self, device_pool, host_indices, device_indices, layer_id, io_backend, **kwargs
    ):
        device_pool.data[device_indices] = self.host_data[host_indices]

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        self.host_data[host_indices] = device_pool.data[device_indices]


class FakeTree:
    def __init__(self, *, insert_prefix=2):
        self.insert_prefix = insert_prefix
        self.inserted = None
        self.unlocked = []

    def path_host_indices(self, node, *, extra_key):
        return torch.tensor([12, 13])

    def inc_host_lock_ref(self, node):
        receipt = object()
        return SimpleNamespace(to_dec_params=lambda: receipt)

    def dec_host_lock_ref(self, node, receipt):
        self.unlocked.append((node, receipt))

    def hisparse_cacheable_len(self, req):
        return 4

    def checkpoint_hisparse_host(self, req, *, host_indices):
        self.inserted = host_indices.clone()
        return InsertResult(prefix_len=self.insert_prefix, total_len=len(host_indices))


def make_adapter(*, with_sidecars=True, insert_prefix=2):
    pool = TrackingHostPool(with_draft=with_sidecars)
    draft = SimpleNamespace(data=torch.zeros(128, dtype=torch.int64))
    pool._set_draft(draft)
    entries = [PoolEntry(
        name=PoolName.KV,
        host_pool=pool,
        device_pool=SimpleNamespace(),
        layer_mapper=lambda layer: layer,
        is_primary_index_anchor=True,
        packed_draft_device_pools=(draft,) if with_sidecars else (),
    )]
    indexer = TrackingIndexer() if with_sidecars else None
    if indexer is not None:
        entries.append(PoolEntry(
            name=PoolName.INDEXER,
            host_pool=indexer,
            device_pool=indexer.device_pool,
            layer_mapper=lambda layer: layer,
        ))
    req_to_token = torch.arange(100, 116).unsqueeze(0)
    adapter = HiSparseHiCache(
        host_pool_group=HostPoolGroup(entries),
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        req_to_host_pool=torch.full((1, 16), -1, dtype=torch.int64),
        req_to_host_pool_allocated_len=torch.zeros(1, dtype=torch.int64),
    )
    tree = FakeTree(insert_prefix=insert_prefix)
    adapter.bind(tree)
    req = SimpleNamespace(
        rid="test",
        kv=SimpleNamespace(
            req_pool_idx=0,
            pd_decode_prefix_len=2,
            cache_protected_len=2,
            cache_inserted_len=0,
        ),
        extra_key=None,
        skip_radix_cache_insert=False,
        refresh_fill_ids=lambda: None,
    )
    return adapter, pool, indexer, draft, tree, req


class TestHiSparseHiCache(CustomTestCase):
    def test_supported_combo_and_l3_gate(self):
        from sglang.srt.arg_groups.hisparse_hook import validate_hisparse_hicache
        from sglang.srt.environ import envs
        from sglang.srt.server_args import ServerArgs

        def args(**overrides):
            return ServerArgs(
                model_path="dummy",
                disaggregation_mode="decode",
                disaggregation_decode_enable_radix_cache=True,
                disaggregation_transfer_backend="mooncake",
                enable_hierarchical_cache=True,
                hicache_ratio=2,
                hicache_host_memory_mode="cache",
                hicache_write_policy="write_through",
                hicache_mem_layout="layer_first",
                **overrides,
            )

        with envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override("python"):
            validate_hisparse_hicache(args(), is_dsa=True, is_v4=False, is_m3=False)
            with self.assertRaisesRegex(ValueError, "HiCache L3 storage"):
                validate_hisparse_hicache(
                    args(hicache_storage_backend="file"),
                    is_dsa=True,
                    is_v4=False,
                    is_m3=False,
                )

    def test_borrow_restore_and_handoff(self):
        adapter, pool, indexer, draft, tree, req = make_adapter()
        self.assertTrue(tree.hisparse_host_only_checkpoint)
        adapter.borrow_prefix(req, host_node="cached", prefix_len=2)
        adapter.restore_prefix(req)

        self.assertEqual(draft.data[100:102].tolist(), [1012, 1013])
        self.assertEqual(indexer.device_pool.data[100:102].tolist(), [2012, 2013])
        adapter.alloc_paged_token_slots(0, start_pos=2, num_tokens=3)
        draft.data[102:104] = torch.tensor([3102, 3103])
        indexer.device_pool.data[102:104] = torch.tensor([4102, 4103])

        adapter.finish(req, cache=True)

        self.assertEqual(tree.inserted.tolist(), [12, 13, 0, 1])
        self.assertEqual(pool.draft_data[0:2].tolist(), [3102, 3103])
        self.assertEqual(indexer.host_data[0:2].tolist(), [4102, 4103])
        self.assertEqual(pool.free_calls, [[2, 3]])
        self.assertEqual(pool.slot_used, {0, 1, 12, 13})
        self.assertEqual(len(tree.unlocked), 1)
        self.assertEqual(req.kv.cache_protected_len, 0)
        self.assertTrue(req.skip_radix_cache_insert)

    def test_duplicate_handoff_frees_only_request_owned_pages(self):
        adapter, pool, indexer, draft, tree, req = make_adapter(
            with_sidecars=False, insert_prefix=4
        )
        adapter.borrow_prefix(req, host_node="cached", prefix_len=2)
        adapter.alloc_paged_token_slots(0, start_pos=2, num_tokens=3)

        adapter.finish(req, cache=True)

        self.assertEqual(tree.inserted.tolist(), [12, 13, 0, 1])
        self.assertEqual(pool.free_calls, [[0, 1], [2, 3]])
        self.assertEqual(pool.slot_used, {12, 13})
        self.assertEqual(len(tree.unlocked), 1)

    def test_abort_frees_only_request_owned_suffix(self):
        adapter, pool, indexer, draft, tree, req = make_adapter(with_sidecars=False)
        adapter.borrow_prefix(req, host_node="cached", prefix_len=2)
        adapter.alloc_paged_token_slots(0, start_pos=2, num_tokens=3)

        adapter.finish(req, cache=False)

        self.assertIsNone(tree.inserted)
        self.assertEqual(pool.free_calls, [[0, 1, 2, 3]])
        self.assertEqual(pool.slot_used, {12, 13})
        self.assertEqual(len(tree.unlocked), 1)
        self.assertTrue(req.skip_radix_cache_insert)

    def test_real_tree_host_insert_match_and_collect(self):
        from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.unified_cache.components import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        allocator = TokenToKVPoolAllocator(
            size=16, dtype=torch.float32, device="cpu", kvcache=None, need_sort=False
        )
        cache = UnifiedRadixCache(CacheInitParams(
            disable=False,
            tree_core_backend="python",
            req_to_token_pool=ReqToTokenPool(
                size=1, max_context_len=16, device="cpu", enable_memory_saver=False
            ),
            token_to_kv_pool_allocator=allocator,
            page_size=2,
            tree_components=(ComponentType.FULL,),
        ))
        cache.tree_core.set_hicache_enabled()
        cache.hisparse_host_only_checkpoint = True
        req = SimpleNamespace(
            full_untruncated_fill_ids=[20, 21, 22, 23],
            owned_kv_len=lambda: 4,
            extra_key=None,
            cache_salt=None,
            skip_radix_cache_insert=False,
            extend_end=4,
            prefix_len=0,
            finished=lambda: False,
            rid="hisparse-running",
        )
        from sglang.srt.mem_cache.common import checkpoint_kv_cache

        checkpoint_kv_cache(req, cache)
        self.assertEqual(req.prefix_len, 4)
        host_indices = torch.tensor([12, 13, 14, 15])

        result = cache.checkpoint_hisparse_host(req, host_indices=host_indices)
        self.assertEqual(result.prefix_len, 0)
        self.assertIsNotNone(result.inserted_host_node)
        collected = cache.path_host_indices(result.inserted_host_node)
        self.assertEqual(collected.tolist(), host_indices.tolist())

        from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams

        matched = cache.match_prefix(MatchPrefixParams(key=RadixKey([20, 21, 22, 23])))
        self.assertEqual(matched.device_prefix_len, 0)
        self.assertEqual(matched.host_hit_length, 4)
        duplicate = cache.checkpoint_hisparse_host(
            req, host_indices=host_indices + 4
        )
        self.assertEqual(duplicate.prefix_len, 4)
        self.assertEqual(
            cache.path_host_indices(result.inserted_host_node).tolist(),
            host_indices.tolist(),
        )
        cache.sanity_check()

    def test_pd_prealloc_returns_only_host_suffix(self):
        from sglang.srt.disaggregation.decode import DecodePreallocQueue
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(
                model_path="dummy",
                disaggregation_mode="decode",
                disaggregation_decode_enable_radix_cache=True,
            ),
            role="scheduler",
        )
        adapter, pool, indexer, draft, tree, req = make_adapter(with_sidecars=False)
        rows = SimpleNamespace(req_to_token=torch.zeros((1, 16), dtype=torch.int32))

        def alloc(reqs):
            reqs[0].kv.req_pool_idx = 0
            return [0]

        def write(location, value):
            (row, columns) = location
            rows.req_to_token[row, columns] = value

        rows.alloc = alloc
        rows.write = write
        allocator = SimpleNamespace(page_size=2, device="cpu")
        allocator.alloc_logical_only = lambda **kwargs: torch.arange(
            kwargs["extend_num_tokens"], dtype=torch.int32
        ) + 100
        coordinator = SimpleNamespace(
            hicache=adapter,
            host_token_len=lambda length: length,
            alloc_host_slots=lambda idx, start, length: adapter.alloc_paged_token_slots(
                idx, start_pos=start, num_tokens=length
            ),
        )
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.req_to_token_pool = rows
        queue.token_to_kv_pool_allocator = allocator
        queue.tree_cache = SimpleNamespace(maybe_hand_to_session=lambda req: None)
        queue.scheduler = SimpleNamespace(enable_hisparse=True, hisparse_coordinator=coordinator)
        queue._uses_swa_tail_prealloc = lambda: False
        queue._radix_full_available = lambda: 1024
        req.origin_input_ids = list(range(5))
        req.output_ids = []
        req.kv.kv_allocated_len = 0
        req.kv.kv_committed_len = 0

        destinations = queue._pre_alloc(
            req, prefix_len=0, total_prefix_len=2, host_node="cached"
        )

        self.assertEqual(destinations.tolist(), [0, 1, 2])
        self.assertEqual(rows.req_to_token[0, :5].tolist(), [100, 101, 102, 103, 104])
        self.assertEqual(adapter.req_to_host_pool[0, :5].tolist(), [12, 13, 0, 1, 2])
        self.assertEqual(req.kv.pd_decode_prefix_len, 2)
        self.assertEqual(req.kv.kv_allocated_len, 5)
        self.assertEqual(req.prefix_len, 0)


if __name__ == "__main__":
    unittest.main()
