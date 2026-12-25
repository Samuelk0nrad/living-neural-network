"""Optional CPU acceleration of a frozen linear layer for long offline evaluations.

This reproduces a particular OpenBLAS accumulation order, in single-threaded
FP32. Test all active batch sizes with the actual weights before every visit.
The caller can always use Weights without this module or a compiler.
See research/round-12/reproduce.md for the explicit build and replay commands.
"""

import argparse
import ctypes
import os
import platform
from collections import defaultdict
from pathlib import Path

import numpy as np

from lab.continual.loop.policy import Weights

LAYOUTS = ((3, 1), (2, 2), (5, 1), (4, 2), (6, 2), (8, 2), (38, 4))
PANELS = ((0, 0, 320), (320, 512, 552), (552, 768, 776))
_SOURCE = Path(__file__).with_suffix(".c")
_BINARY = _SOURCE.parents[2] / ".cache" / "r12" / "checked-projection.so"


def _backend():
    if platform.machine() != "x86_64" or os.environ.get("OPENBLAS_NUM_THREADS") != "1":
        raise RuntimeError("Expected the local single-thread x86-64 setup")
    cpu = np._core._multiarray_umath.__cpu_features__
    if not (cpu.get("AVX2") and cpu.get("FMA3")):
        raise RuntimeError("Missing AVX2/FMA3")
    directory = Path(np.__file__).resolve().parents[1] / "numpy.libs"
    (blas_path,) = directory.glob("libscipy_openblas64*.so")
    blas = ctypes.CDLL(str(blas_path))
    blas.scipy_openblas_get_corename64_.restype = ctypes.c_char_p
    if blas.scipy_openblas_get_corename64_() != b"Haswell" or blas.scipy_openblas_get_num_threads64_() != 1:
        raise RuntimeError("Different OpenBLAS arithmetic or active thread count")
    if _BINARY.stat().st_mtime_ns < _SOURCE.stat().st_mtime_ns:
        raise RuntimeError("Recompile the local C source")
    fn = ctypes.CDLL(str(_BINARY)).project_shared_v1
    floats = np.ctypeslib.ndpointer(dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
    indices = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    fn.argtypes = [floats, floats, floats, indices, indices, floats, ctypes.c_int]
    fn.restype = None
    return fn


def _modes(rows):
    # Reproduce the two accumulation orders observed on this installation.
    # Within each life there are groups of 12 rows and a possible 8/4/1–3 tail.
    # A true bit selects two running sums, for the even and odd inputs.
    alt = np.zeros((rows, 64), bool)
    full = rows // 12 * 12
    cols = np.arange(0, 512, 8)
    alt[:full] = (np.arange(full)[:, None] % 12 < 6) & np.isin(cols % 256, [0, 248])[None]
    if rows % 12 >= 8:
        alt[full : full + 8, :32] = True
    elif rows % 12 >= 4:
        alt[full : full + 4] = True
    return alt


def _plan(batch, mask, pairs, motors):
    """Make private lookup tables. Padding is for the final partial SIMD tile."""
    tasks, data, seen = [], [], {}
    for tile, (j, h) in enumerate(pairs):
        signature = np.tile(mask[:, j], batch)
        for mode in (0, 1):
            indices = np.flatnonzero(signature == mode)
            if not len(indices):
                continue
            key = signature.tobytes(), mode
            if key not in seen:
                jobs = []
                first = len(data)
                data.extend(indices)
                data.extend([0] * 6)
                for begin, mid, end in PANELS:
                    groups = offset = 0
                    if mid:
                        # Both keys include the life. Never share across lives.
                        if mid == 512:
                            keys = indices // len(mask) * motors + indices % motors
                        else:
                            keys = indices // motors
                        _, sample, inverse = np.unique(keys, return_index=True, return_inverse=True)
                        if len(sample) * 1.25 < len(indices):
                            offset, groups = len(data), len(sample)
                            data.extend(indices[sample])
                            data.extend([0] * 6)
                            data.extend(inverse)
                            data.extend([0] * 6)
                    jobs.append([first, len(indices), mode, begin, mid, end, offset, groups])
                seen[key] = jobs
            tasks.extend([[8 * j, 8 * h, tile, *job] for job in seen[key]])
    plan = np.asarray(tasks, dtype=np.int32)
    rows = np.asarray(data, dtype=np.int32)
    if plan.shape != (len(tasks), 11) or rows.min() < 0 or rows.max() >= batch * len(mask):
        raise RuntimeError("Invalid row schedule")
    plan.setflags(write=False)
    rows.setflags(write=False)
    return plan, rows


class _Kernel:
    def __init__(self, fn, net, layout):
        self.fn = fn
        self.sensors, self.motors = layout
        self.count = self.sensors * self.motors
        mask = _modes(self.count)
        signatures = defaultdict(list)
        for j, sig in enumerate(mask.T):
            signatures[sig.tobytes()].append(j)
        pairs = []
        for cols in signatures.values():
            pairs.extend(zip(cols[::2], cols[1::2], strict=True))
        if sorted(j for pair in pairs for j in pair) != list(range(64)):
            raise RuntimeError("Missing output lanes")
        packed = net.mix.reshape(64, 8, 776)[np.array(pairs)].transpose(0, 3, 1, 2)
        self.weights = np.ascontiguousarray(packed)
        self.weights.setflags(write=False)
        self.plans = {b: _plan(b, mask, pairs, self.motors) for b in range(1, 9)}

    def raw(self, p):
        if p.shape != (len(p), self.sensors, self.motors, 776):
            raise ValueError("Invalid packed input")
        plan, rows = self.plans[len(p)]
        result = np.empty((*p.shape[:-1], 512), dtype=np.float32)
        scratch = np.empty(32 * (len(p) * self.count + 6), dtype=np.float32)
        self.fn(self.weights, p, result, plan, rows, scratch, len(plan))
        return result

    def check(self, net, *, families=1):
        return check_products(self.raw, net, self.sensors, self.motors, families=families)


def check_products(product, net, sensors, motors, *, families=1):
    """Compare every possible number of active rows to the original NumPy reduction."""
    if type(families) is not int or families not in range(1, 5):
        raise ValueError("Check one to four input families")
    rng = np.random.default_rng([258608231, sensors, motors])
    checked = 0
    for batch in range(1, 9):
        shape = (batch, sensors, motors, 776)
        for family in range(families):
            if family == 0:
                p = rng.standard_normal(size=shape, dtype=np.float32)
            elif family == 1:
                p = rng.choice(np.array([0.0, -0.0, 0.5, -1.0, 1.0, 0.0, 0.0], dtype=np.float32), size=shape)
            elif family == 2:
                p = np.ldexp(
                    rng.standard_normal(size=shape, dtype=np.float32),
                    rng.integers(-42, 43, size=shape, dtype=np.int32),
                )
            else:
                p = np.zeros(shape, dtype=np.float32)
                p[..., 1::2] = -0.0
            p[..., 256:512] = p[:, :1, :, 256:512]
            p[..., 512:768] = p[:, :, :1, 512:768]
            expected = (p.reshape(batch, -1, 776) @ net.mix.T).reshape(*shape[:-1], 512)
            raw = product(p)
            if (
                raw.shape != expected.shape
                or raw.dtype != expected.dtype
                or not np.isfinite(raw).all()
                or raw.tobytes() != expected.tobytes()
                or (raw + net.mix_bias).tobytes() != net.project_inputs(p).tobytes()
            ):
                raise RuntimeError(f"FP32 mismatch on {shape}, input family {family}")
            checked += raw.size
    return checked


class _Checked(Weights):
    def __init__(self, net, fn, layouts, strict):
        # A pickle round trip may make an otherwise frozen array writable.
        # Isolate all four arrays before retaining a persistent packed copy.
        super().__init__(
            *(a.copy(order="C") for a in net.arrays),
            attention=net.attention,
            change=net.change,
            time_feature=net.time_feature,
            query=net.query,
        )
        self._kernels = {shape: _Kernel(fn, self, shape) for shape in layouts}
        self._strict = strict
        self._source = net
        self._checked = sum(kernel.check(net) for kernel in self._kernels.values())

    def __reduce__(self):
        # Never serialize a native function pointer or reuse a previous gate.
        return _restore, (self._source, tuple(self._kernels), self._strict)

    def project_inputs(self, p):
        if (
            type(p) is not np.ndarray
            or p.ndim != 4
            or p.shape[3] != 776
            or p.dtype != np.float32
            or not p.flags.c_contiguous
            or not p.flags.aligned
            or len(p) not in range(1, 9)
        ):
            return super().project_inputs(p)
        kernel = self._kernels.get(p.shape[1:3])
        if kernel is None or not np.isfinite(p).all():
            return super().project_inputs(p)
        # Compare *bits*, including signed zeros. Alternate pooling experiments
        # can supply private motor or sensor summaries. Use NumPy in that case.
        bits = p.view(np.uint32)
        if not (
            (bits[..., 320:512] == bits[:, :1, :, 320:512]).all()
            and (bits[..., 552:768] == bits[:, :, :1, 552:768]).all()
        ):
            return super().project_inputs(p)
        raw = kernel.raw(p)
        if not np.isfinite(raw).all():
            return super().project_inputs(p)
        raw += self.mix_bias
        return raw


def _restore(net, layouts, strict):
    return accelerate(net, strict=strict, layout=layouts[0] if len(layouts) == 1 else None)


def accelerate(net, *, layout=None, strict=False):
    """A fresh parity gate per call. Unsupported models keep NumPy even in strict mode."""
    if type(net) is _Checked:
        net = net._source
    if (
        type(net) is not Weights
        or net.width != 256
        or net.time_feature
        or any(type(a) is not np.ndarray or a.dtype != np.float32 or not a.flags.c_contiguous for a in net.arrays)
    ):
        return net
    if layout is not None and layout not in LAYOUTS:
        return net
    try:
        return _Checked(net, _backend(), LAYOUTS if layout is None else (layout,), strict)
    except (ArithmeticError, AttributeError, OSError, RuntimeError, TypeError, ValueError):
        if strict:
            raise
        return net


def for_visit(net, body, seed):
    """Check the real layout before a frozen evaluation. Never require packing for narrow models."""
    if net.width != 256:
        return net
    from .. import motion_check

    probe = motion_check.body(body, int(seed))
    tested = accelerate(net, layout=(len(probe.observation), probe.motors), strict=True)
    if tested is net:
        raise RuntimeError("The requested packed projection is unavailable for this wide visit")
    return tested


def _demo():
    import time

    parser = argparse.ArgumentParser(description="Off-study projection self-test only")
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(952711)

    def model(d):
        shapes = ((2 * d, 3 * d + 8), (2 * d,), (8, d), (8,))
        return Weights(
            *(rng.normal(0, 0.026, size=shape).astype(np.float32) for shape in shapes), attention=True, change=40.0
        )

    original = model(256)
    fast = accelerate(original, strict=True)
    if fast is original:
        raise RuntimeError("No compatible kernel")
    print(f"Raw and biased products matched on {fast._checked:,} floats.", flush=True)
    narrow = model(128)
    if accelerate(narrow, strict=True) is not narrow or accelerate(original, layout=(5, 2)) is not original:
        raise AssertionError("Unexpected fallback behavior")
    x = rng.normal(size=(8, 4, 2, 776)).astype(np.float32)
    for packet in (x, x.astype(float), x[:, ::-1], x[:, :3].copy(), np.concatenate((x, x))):
        if fast.project_inputs(packet).tobytes() != original.project_inputs(packet).tobytes():
            raise AssertionError("NumPy fallback changed")
    if args.stress:
        total = sum(k.check(original, families=4) for k in fast._kernels.values())
        print(f"Stress comparison matched on {total:,} floats.", flush=True)
    print(f"Fallbacks passed. CPU {time.process_time():.2f}s.", flush=True)


if __name__ == "__main__":
    _demo()
