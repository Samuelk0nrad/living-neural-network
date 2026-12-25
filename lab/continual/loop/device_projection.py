"""Optional checked FP32 projection to reduce CPU heat in long offline visits.

The caller supplies a single-process lifetime. Never import or activate this
helper in training, the live viewer or the standard NumPy reference path.
"""

import ctypes
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import fast_projection
from .policy import Weights

LAYOUT = (38, 4)
_SOURCE = Path(__file__).with_suffix(".cu")
_BINARY = _SOURCE.parents[2] / ".cache" / "r12" / "checked-device.so"


def _library():
    if _BINARY.stat().st_mtime_ns < _SOURCE.stat().st_mtime_ns:
        raise RuntimeError("Recompile the local CUDA source")
    lib = ctypes.CDLL(str(_BINARY))
    floats = np.ctypeslib.ndpointer(dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
    slot = ctypes.c_void_p
    lib.projection_error.argtypes = [ctypes.c_int]
    lib.projection_error.restype = ctypes.c_char_p
    lib.projection_create.argtypes = [floats, ctypes.POINTER(slot)]
    lib.projection_close.argtypes = [slot]
    lib.projection_run.argtypes = [slot, floats, floats, ctypes.c_int]
    return lib


class _DeviceWeights(Weights):
    """One checked, private copy of a frozen linear layer, valid until the visit ends."""

    def __init__(self, net):
        if type(net) is not Weights or net.width != 256 or net.time_feature:
            raise ValueError("Expected the original width-256 weights")
        super().__init__(
            *(a.copy(order="C") for a in net.arrays), attention=net.attention, change=net.change, query=net.query
        )
        self._lib = _library()
        self._slot = ctypes.c_void_p()
        self._pid = os.getpid()
        self._check(self._lib.projection_create(np.ascontiguousarray(self.mix.T), ctypes.byref(self._slot)))

    def __reduce__(self):
        raise TypeError("A live CUDA slot belongs to a single worker")

    def _check(self, status):
        if status:
            raise RuntimeError(self._lib.projection_error(status).decode())

    def close(self):
        if self._pid != os.getpid():
            raise RuntimeError("Cannot free a slot inherited from another process")
        if self._slot.value:
            status = self._lib.projection_close(self._slot)
            self._slot.value = None
            self._check(status)

    def raw(self, p):
        if self._pid != os.getpid() or not self._slot.value:
            raise RuntimeError("No current CUDA slot")
        if (
            type(p) is not np.ndarray
            or p.ndim != 4
            or p.shape[1:] != (*LAYOUT, 776)
            or not 1 <= len(p) <= 8
            or p.dtype != np.float32
            or not p.flags.c_contiguous
            or not p.flags.aligned
            or not np.isfinite(p).all()
        ):
            raise ValueError("Unexpected device input")
        raw = np.empty((*p.shape[:-1], 512), dtype=np.float32)
        self._check(self._lib.projection_run(self._slot, p, raw, len(p)))
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite projection")
        return raw

    def project_inputs(self, p):
        result = self.raw(p)
        result += self.mix_bias
        return result


@contextmanager
def for_visit(net, body, seed, *, families=1):
    """Verify every active batch length on the real weights before the first command."""
    from .. import motion_check

    probe = motion_check.body(body, int(seed))
    shape = len(probe.observation), probe.motors
    if net.width != 256 or shape != LAYOUT:
        yield fast_projection.for_visit(net, body, seed)
        return
    tested = _DeviceWeights(net)
    try:
        fast_projection.check_products(tested.raw, net, *LAYOUT, families=families)
        yield tested
    finally:
        tested.close()
