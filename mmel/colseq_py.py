"""colseq_py.py — ctypes bridge for libcolseq (W7 collective_seq) over libcsengine.

ColSeq wraps a collective-sequencer built on an EXISTING cseng_ctx (obtained from
csengine_py.CsEngine). The on-device gate (W7) replaces a per-all-reduce host
mark_step with an SOB/monitor the consumer compute queue waits on. C primitive
proven on-card (colseq_test PART 1 PASS, 2026-06-25); this is its Python surface.

In a live TP=8 serve every card is EBUSY -> the cseng_ctx must be an ATTACHED fd
(cseng_attach, not yet built). On an idle box CsEngine opens a free card and this
bridge validates the full mechanism through Python end-to-end.
"""
from __future__ import annotations

import ctypes
import os
from ctypes import (POINTER, byref, c_char_p, c_int, c_long, c_uint32, c_uint64,
                    c_void_p)


class ColSeqError(RuntimeError):
    pass


def _default_lib_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "libcolseq.so")


class ColSeq:
    """A W7 collective-sequencer over an existing cseng_ctx pointer (int)."""

    def __init__(self, cseng_ctx_ptr, n_slots: int, lib_path=None):
        self._lib = ctypes.CDLL(lib_path or _default_lib_path())
        self._bind()
        self._cs = self._lib.colseq_create(c_void_p(cseng_ctx_ptr), c_int(n_slots))
        if not self._cs:
            err = self._lib.colseq_global_last_error()
            raise ColSeqError("colseq_create: " + (err.decode() if err else "?"))

    def _bind(self):
        L = self._lib
        L.colseq_create.argtypes = [c_void_p, c_int]
        L.colseq_create.restype = c_void_p
        L.colseq_destroy.argtypes = [c_void_p]
        L.colseq_destroy.restype = None
        L.colseq_last_error.argtypes = [c_void_p]
        L.colseq_last_error.restype = c_char_p
        L.colseq_global_last_error.argtypes = []
        L.colseq_global_last_error.restype = c_char_p
        L.colseq_consumer_wait.argtypes = [c_void_p, c_int, c_int, POINTER(c_uint64)]
        L.colseq_consumer_wait.restype = c_int
        L.colseq_producer_signal.argtypes = [c_void_p, c_int, c_int, c_void_p]
        L.colseq_producer_signal.restype = c_int
        L.colseq_set_producer_seq.argtypes = [c_void_p, c_int, c_uint64]
        L.colseq_set_producer_seq.restype = c_int
        L.colseq_slot_sob.argtypes = [c_void_p, c_int, POINTER(c_uint32), POINTER(c_uint64)]
        L.colseq_slot_sob.restype = c_int
        L.colseq_get_counters.argtypes = [c_void_p, POINTER(c_long), POINTER(c_long), POINTER(c_long)]
        L.colseq_get_counters.restype = None
        L.colseq_reset_counters.argtypes = [c_void_p]
        L.colseq_reset_counters.restype = None

    def producer_signal(self, slot: int, completion_queue: int) -> None:
        """P2: emit the 'collective-done' SIGNAL on completion_queue (raises LOUD)."""
        if self._lib.colseq_producer_signal(self._cs, c_int(slot),
                                            c_int(completion_queue), None) != 0:
            raise self._err("producer_signal slot=%d" % slot)

    def consumer_wait(self, slot: int, consumer_queue: int) -> int:
        """Gate consumer_queue on the slot's SOB on-device. 1=armed, 0=already-done."""
        w = c_uint64(0)
        r = self._lib.colseq_consumer_wait(self._cs, c_int(slot), c_int(consumer_queue),
                                           byref(w))
        if r < 0:
            raise self._err("consumer_wait slot=%d" % slot)
        return r

    def set_producer_seq(self, slot: int, producer_seq: int) -> None:
        """P1: record HCCL's external-event/collective CS seq for the slot."""
        if self._lib.colseq_set_producer_seq(self._cs, c_int(slot),
                                             c_uint64(producer_seq)) != 0:
            raise self._err("set_producer_seq slot=%d" % slot)

    def slot_sob(self, slot: int):
        """P1: the slot's SOB id + abs cfg addr (to bind HCCL's completion event)."""
        sid, cfg = c_uint32(0), c_uint64(0)
        if self._lib.colseq_slot_sob(self._cs, c_int(slot), byref(sid), byref(cfg)) != 0:
            raise self._err("slot_sob slot=%d" % slot)
        return int(sid.value), int(cfg.value)

    def counters(self):
        a, b, s = c_long(0), c_long(0), c_long(0)
        self._lib.colseq_get_counters(self._cs, byref(a), byref(b), byref(s))
        return int(a.value), int(b.value), int(s.value)

    def _err(self, what):
        m = self._lib.colseq_last_error(self._cs)
        return ColSeqError(what + ": " + (m.decode() if m else "?"))

    def destroy(self):
        if getattr(self, "_cs", None):
            self._lib.colseq_destroy(self._cs)
            self._cs = None
