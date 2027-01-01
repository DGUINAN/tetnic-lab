"""ctypes binding of libveltra_vt.so (engine/vt_api.h)."""
from __future__ import annotations

import ctypes
import json
import os

_I32P = ctypes.POINTER(ctypes.c_int32)


def _find_lib() -> str:
    p = os.environ.get("VELTRA_VT_LIB")
    if p:
        return p
    here = os.path.dirname(os.path.abspath(__file__))
    for c in (os.path.join(here, "libveltra_vt.so"), os.path.join(here, "..", "..", "build", "libveltra_vt.so")):
        if os.path.exists(c):
            return os.path.abspath(c)
    raise RuntimeError("libveltra_vt.so not found: set VELTRA_VT_LIB")


class VtEngine:
    def __init__(self, vlt_path: str, threads: int, max_ctx: int):
        lib = self.lib = ctypes.CDLL(_find_lib())
        lib.vt_open.restype = ctypes.c_void_p
        lib.vt_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.vt_close.argtypes = [ctypes.c_void_p]
        lib.vt_info_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        lib.vt_kv_bytes_per_block.restype = ctypes.c_int64
        lib.vt_kv_bytes_per_block.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.vt_bind_kv.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_char_p, ctypes.c_int]
        lib.vt_set_state_slots.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.vt_reset_slot.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.vt_step.argtypes = [ctypes.c_void_p, ctypes.c_int, _I32P, _I32P, _I32P, _I32P, ctypes.c_int, _I32P, _I32P,
                                ctypes.POINTER(ctypes.c_float), ctypes.c_char_p, ctypes.c_int]
        lib.vt_restore.argtypes = [ctypes.c_void_p, ctypes.c_int, _I32P, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.vt_stats_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        lib.vt_set_snapshot_budget.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        lib.vt_drop_snapshots.argtypes = [ctypes.c_void_p]
        self._err = ctypes.create_string_buffer(1024)
        self.h = lib.vt_open(vlt_path.encode(), threads, max_ctx, self._err, 1024)
        if not self.h:
            raise RuntimeError(f"veltra: {self._err.value.decode()}")
        buf = ctypes.create_string_buffer(4096)
        lib.vt_info_json(self.h, buf, 4096)
        self.info = json.loads(buf.value.decode())
        lib.vt_meta_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        n = lib.vt_meta_json(self.h, None, 0)
        mb = ctypes.create_string_buffer(n + 1)
        lib.vt_meta_json(self.h, mb, n + 1)
        self.meta = json.loads(mb.value.decode())

    def kv_bytes_per_block(self, block_size: int) -> int:
        return int(self.lib.vt_kv_bytes_per_block(self.h, block_size))

    def bind_kv(self, ptr: int, nbytes: int, num_blocks: int, block_size: int) -> None:
        if self.lib.vt_bind_kv(self.h, ptr, nbytes, num_blocks, block_size, self._err, 1024) != 0:
            raise RuntimeError(f"veltra: {self._err.value.decode()}")

    def set_state_slots(self, n: int) -> None:
        if self.lib.vt_set_state_slots(self.h, n, self._err, 1024) != 0:
            raise RuntimeError(f"veltra: {self._err.value.decode()}")

    def reset_slot(self, slot: int) -> None:
        self.lib.vt_reset_slot(self.h, slot)

    def step(self, q_start, tokens, start_pos, block_tables, bt_stride: int, n_blocks, slots, logits) -> None:
        """All int arrays: contiguous int32 torch CPU tensors; logits: contiguous float32 [n_req, vocab]."""
        p = lambda t: ctypes.cast(t.data_ptr(), _I32P)  # noqa: E731
        n_req = int(q_start.numel()) - 1
        rc = self.lib.vt_step(self.h, n_req, p(q_start), p(tokens), p(start_pos), p(block_tables), bt_stride, p(n_blocks),
                              p(slots) if slots is not None else None,
                              ctypes.cast(logits.data_ptr(), ctypes.POINTER(ctypes.c_float)), self._err, 1024)
        if rc != 0:
            raise RuntimeError(f"veltra: {self._err.value.decode()}")

    def restore(self, slot: int, table, n_blocks: int, pos: int) -> int:
        """Hybrid prefix-cache hit: load the state at `pos` (block boundary) into `slot`. 0 ok, 2 no snapshot."""
        rc = self.lib.vt_restore(self.h, slot, ctypes.cast(table.data_ptr(), _I32P), n_blocks, pos, self._err, 1024)
        if rc == 1:
            raise RuntimeError(f"veltra: {self._err.value.decode()}")
        return rc

    def set_snapshot_budget(self, mb: int) -> None:
        self.lib.vt_set_snapshot_budget(self.h, mb)

    def drop_snapshots(self) -> None:
        self.lib.vt_drop_snapshots(self.h)

    def stats(self) -> dict:
        buf = ctypes.create_string_buffer(512)
        self.lib.vt_stats_json(self.h, buf, 512)
        return json.loads(buf.value.decode())

    def close(self) -> None:
        if self.h:
            self.lib.vt_close(self.h)
            self.h = None
