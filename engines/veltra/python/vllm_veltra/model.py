"""VeltraForCausalLM: a tetnic-vllm model whose forward is one Veltra vt_step over the scheduler step.

Paged KV: ONE virtual attention layer. Its vLLM page (one block of `block_size` positions) is exactly one Veltra KV block: int8 K and V of
every KV layer, [k|v][layer][kv_head][block_size][head_dim] (KvCache::init_paged_page). vLLM allocates, shares (prefix cache) and frees
the block ids; Veltra reads and writes the bytes. The fp32 row scales live in a Veltra-owned side array of the same page shape.

Logits: vt_step returns the logits after the last token of every request of the step. forward() returns one row per token (only the
row index is meaningful); compute_logits() maps the sampled rows (the last token of each request) back to those logits.
Hybrid models (Qwen4: DeltaNet / PLE / QSA): the QSA indexer keys live in the pages with the KV. Each running request gets a
Veltra-owned slot for its recurrent state (DeltaNet + PLE), keyed by vLLM's request id (strata_note_batch, called by tetnic-vllm's runner
before every forward). Prefix caching: Veltra keeps the recurrent state at the end of every completed block, keyed by the block id
(budget VELTRA_SNAP_MB, default 8192); a request that vLLM starts at a cached position k*block_size restores it. Use a large
--block-size for hybrid models (cache hits land on block boundaries; one snapshot per block). A missing snapshot (evicted) is an
error in this version.
P1 limits: no prompt logprobs, no speculative decoding inside vLLM.
"""
from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import (AttentionBackend, AttentionMetadataBuilder, CommonAttentionMetadata,
                                       MultipleOf)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout

from ._lib import VtEngine

VELTRA_BLOCK_ALIGN = 128   # Veltra's chunked GQA kernels read 128 consecutive positions as consecutive rows


# ---------------------------------------------------------------- attention metadata (what vt_step needs, nothing else)

@dataclass
class VeltraMetadata:
    num_reqs: int
    num_actual_tokens: int
    query_start_loc_cpu: torch.Tensor   # [num_reqs + 1] int32
    seq_lens_cpu: torch.Tensor          # [num_reqs] int32 (computed + scheduled)
    block_table: torch.Tensor           # [num_reqs, max_blocks] int32


class VeltraMetadataBuilder(AttentionMetadataBuilder[VeltraMetadata]):
    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(None)

    def build(self, common_prefix_len: int, common_attn_metadata: CommonAttentionMetadata,
              fast_build: bool = False) -> VeltraMetadata:
        m = common_attn_metadata
        n = m.num_reqs
        seq = m.seq_lens[:n]
        return VeltraMetadata(num_reqs=n, num_actual_tokens=m.num_actual_tokens,
                              query_start_loc_cpu=m.query_start_loc_cpu[:n + 1].to(torch.int32),
                              seq_lens_cpu=seq.to("cpu", torch.int32),
                              block_table=m.block_table_tensor[:n].to("cpu", torch.int32))


class _NoImpl:
    """vLLM reads a few attributes of a layer's impl; Veltra computes everything in the model."""
    supports_dcp = False
    supports_pcp = False
    can_return_lse_for_decode = False
    need_to_return_lse_for_decode = False
    sliding_window = None
    logits_soft_cap = None
    alibi_slopes = None
    sinks = None
    kv_sharing_target_layer_name = None
    kv_cache_dtype = "int8"
    attn_type = "decoder"

    def __init__(self, num_heads: int, num_kv_heads: int, head_size: int):
        self.num_heads, self.num_kv_heads, self.head_size = num_heads, num_kv_heads, head_size
        self.scale = head_size ** -0.5


class VeltraBackend(AttentionBackend):
    accept_output_buffer: bool = False

    @staticmethod
    def get_name() -> str:
        return "VELTRA"

    @staticmethod
    def get_impl_cls():
        return _NoImpl

    @staticmethod
    def get_builder_cls():
        return VeltraMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [MultipleOf(VELTRA_BLOCK_ALIGN)]

    @classmethod
    def supported_kv_cache_layouts(cls):
        return (KVCacheLayout.LBHNC,)

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return True

    @classmethod
    def supports_head_size_v(cls, head_size: int, head_size_v: int) -> bool:
        return True

    @classmethod
    def supports_dtype(cls, dtype: torch.dtype) -> bool:
        return True

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return False


class VeltraKVLayer(nn.Module, AttentionLayerBase):
    """The virtual attention layer: one vLLM page per Veltra KV block, all KV layers in it."""
    supports_dcp = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str, engine: VtEngine):
        super().__init__()
        info = engine.info
        self.prefix, self.engine = prefix, engine
        # vLLM sees one "head" whose per-token bytes = Veltra's page bytes per position (int8 K/V of every KV layer + QSA keys)
        bpt = engine.kv_bytes_per_block(VELTRA_BLOCK_ALIGN) // VELTRA_BLOCK_ALIGN
        self.hs, self.hs_v = bpt // 2, bpt - bpt // 2
        self.num_heads = self.num_kv_heads = 1
        self.head_size = self.hs
        self.kv_cache = torch.tensor([])
        self.impl = _NoImpl(1, 1, self.hs)
        self.block_size = 0
        self.num_blocks = 0
        ctx = vllm_config.compilation_config.static_forward_context
        if prefix in ctx:
            raise ValueError(f"Duplicate layer name: {prefix}")
        ctx[prefix] = self

    def get_attn_backend(self):
        return VeltraBackend

    def _spec(self, block_size: int) -> AttentionSpec:
        return AttentionSpec(block_size=block_size, num_kv_heads=1, head_size=self.hs, head_size_v=self.hs_v, dtype=torch.int8)

    def get_kv_cache_config(self, vllm_config: VllmConfig):
        bs = vllm_config.cache_config.block_size
        if bs % VELTRA_BLOCK_ALIGN != 0:
            raise ValueError(f"vllm-veltra: --block-size must be a multiple of {VELTRA_BLOCK_ALIGN} (got {bs})")
        self.block_size = bs
        spec = self._spec(bs)
        assert spec.page_size_bytes == self.engine.kv_bytes_per_block(bs), (spec.page_size_bytes, self.engine.kv_bytes_per_block(bs))
        return FullAttentionManager.layer_config(spec)

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        """kv_cache: this layer's view of vLLM's buffer, [blocks, heads, block_size, ...] int8; block b = bytes [b * page, (b+1) * page)."""
        self.kv_cache = kv_cache
        page = self.engine.kv_bytes_per_block(self.block_size)
        n_blocks = int(kv_cache.shape[0])
        if kv_cache.dtype != torch.int8 or kv_cache.stride(0) * kv_cache.element_size() != page:
            raise ValueError(f"vllm-veltra: expected int8 pages of {page} bytes, got {kv_cache.dtype} shape {tuple(kv_cache.shape)} "
                             f"stride {kv_cache.stride()}")
        self.num_blocks = n_blocks
        self.engine.bind_kv(kv_cache.data_ptr(), n_blocks * page, n_blocks, self.block_size)


# ---------------------------------------------------------------- the model

class VeltraForCausalLM(nn.Module):
    """config.json: {"architectures": ["VeltraForCausalLM"], "veltra_model": "/path/model.vlt", ... HF fields for vLLM's sizing}."""

    supports_pp: ClassVar[bool] = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        self.vllm_config = vllm_config
        hf = vllm_config.model_config.hf_config
        vlt = getattr(hf, "veltra_model", None) or os.environ.get("VELTRA_MODEL")
        if not vlt:
            raise ValueError("vllm-veltra: config.json needs \"veltra_model\": the .vlt path")
        threads = int(os.environ.get("VELTRA_THREADS", "0"))
        self.engine = VtEngine(vlt, threads, vllm_config.model_config.max_model_len + 8)
        self.hybrid = bool(self.engine.info.get("hybrid"))
        if self.hybrid:
            if not vllm_config.cache_config.enable_prefix_caching:
                self.engine.set_snapshot_budget(0)
            self.n_slots = int(vllm_config.scheduler_config.max_num_seqs)
            self.engine.set_state_slots(self.n_slots)
            self._slot_of: dict[str, int] = {}      # vLLM request id -> slot
            self._slot_used: list[int] = [0] * self.n_slots   # step counter of last use (LRU)
            self._clock = 0
            self._req_ids: list[str] | None = None
        self.vocab = int(self.engine.info["vocab"])
        self.hidden = int(hf.hidden_size)
        self.kv = VeltraKVLayer(vllm_config=vllm_config, prefix=f"{prefix}veltra_kv" if not prefix else f"{prefix}.veltra_kv",
                                engine=self.engine)
        self._logits = torch.empty(0, self.vocab, dtype=torch.float32)
        self._n_req = 0
        self._warmup = False

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros(input_ids.numel(), self.hidden, device=input_ids.device)

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor | None, positions: torch.Tensor, intermediate_tensors=None,
                inputs_embeds=None, **kwargs) -> torch.Tensor:
        n_tok = int(input_ids.numel()) if input_ids is not None else int(positions.shape[-1])
        out = torch.zeros(n_tok, self.hidden, dtype=self.vllm_config.model_config.dtype)
        md = get_forward_context().attn_metadata
        if isinstance(md, list):
            md = md[0]
        if not isinstance(md, dict) or not md or self.kv.num_blocks == 0:
            self._n_req = 0
            self._warmup = True
            return out   # memory profiling / warm-up without a KV pool
        m: VeltraMetadata = md[self.kv.prefix]
        n = m.num_reqs
        qsl = m.query_start_loc_cpu.contiguous()
        T = int(qsl[n])
        tokens = input_ids[:T].to("cpu", torch.int32).contiguous()
        pos = positions[-1] if positions.dim() == 2 else positions
        start = pos[qsl[:n].long()].to("cpu", torch.int32).contiguous()
        bt = m.block_table.contiguous()
        q_len = qsl[1:] - qsl[:-1]
        n_blocks = ((start + q_len + self.kv.block_size - 1) // self.kv.block_size).to(torch.int32).contiguous()
        if n_blocks.numel() and int(n_blocks.max()) > bt.shape[1]:
            raise RuntimeError(f"vllm-veltra: block table too short ({bt.shape[1]} < {int(n_blocks.max())})")
        if self._logits.shape[0] < n:
            self._logits = torch.empty(max(n, 2 * self._logits.shape[0]), self.vocab, dtype=torch.float32)
        slots = self._slots(bt, start, n_blocks) if self.hybrid else None
        self.engine.step(qsl, tokens, start, bt, int(bt.shape[1]), n_blocks, slots, self._logits)
        self._n_req = n
        self._warmup = False
        # row i carries its token index (checked in compute_logits when the dtype holds it exactly)
        self._last = (qsl[1:] - 1).long()
        if out.dtype == torch.float32:
            out[:, 0] = torch.arange(n_tok, dtype=torch.float32)
        return out

    def strata_note_batch(self, input_batch, req_states=None, all_rows=None) -> None:
        """tetnic-vllm's runner announces the next forward's batch: row r of the attention metadata is input_batch.req_ids[r]."""
        self._req_ids = list(input_batch.req_ids[: input_batch.num_reqs])

    def _slots(self, bt: torch.Tensor, start: torch.Tensor, n_blocks: torch.Tensor) -> torch.Tensor:
        """State slot per request (by request id). Position 0: reset. A new request at position > 0 is a prefix-cache hit: restore."""
        ids, self._req_ids = self._req_ids, None
        if ids is None or len(ids) != bt.shape[0]:
            raise RuntimeError("vllm-veltra: hybrid models need tetnic-vllm's strata_note_batch hook (request ids per row)")
        self._clock += 1
        live = set(ids)
        out = []
        for r, (rid, st) in enumerate(zip(ids, start.tolist())):
            s = self._slot_of.get(rid)
            new = s is None
            if new:
                taken = set(self._slot_of.values())
                free = [i for i in range(self.n_slots) if i not in taken]
                if not free:   # the least recently used slot of a request that is not in this step (finished or waiting)
                    victims = [(self._slot_used[v], k) for k, v in self._slot_of.items() if k not in live]
                    if not victims:
                        raise RuntimeError("vllm-veltra: more running requests than state slots (max_num_seqs)")
                    _, k = min(victims)
                    free = [self._slot_of.pop(k)]
                s = free[0]
                self._slot_of[rid] = s
            if st == 0:
                self.engine.reset_slot(s)
            elif new:
                rc = self.engine.restore(s, bt[r].contiguous(), int(n_blocks[r]), st)
                if rc != 0:
                    raise RuntimeError(f"vllm-veltra: request {rid} starts at cached position {st} but its state snapshot is gone "
                                       f"(raise VELTRA_SNAP_MB); stats {self.engine.stats()}")
            self._slot_used[s] = self._clock
            out.append(s)
        return torch.tensor(out, dtype=torch.int32)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        n = hidden_states.shape[0]
        if self._warmup:
            # the runner's profile run samples dummy rows after a forward that had no KV pool: no engine step ran
            return torch.zeros(n, self.vocab, dtype=torch.float32)
        if n != self._n_req:
            raise NotImplementedError(f"vllm-veltra P1: logits for {n} rows, the step had {self._n_req} requests "
                                      "(prompt logprobs and in-vLLM speculative decoding are not supported yet)")
        if hidden_states.dtype == torch.float32 and n:
            got = hidden_states[:, 0].long()
            if not torch.equal(got, self._last):
                raise RuntimeError(f"vllm-veltra: sampled rows {got.tolist()[:8]} are not the last tokens {self._last.tolist()[:8]}")
        return self._logits[:n].clone()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        for _ in weights:
            pass
        return set()
