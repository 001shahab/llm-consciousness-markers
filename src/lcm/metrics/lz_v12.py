"""v1.2 fast LZ76 (pilot deviation R7, 2026-12-17). NEW file; the frozen v1.0 src/lcm/metrics/lz.py is not modified.

Speed-only change. `lz76` (pure Python, frozen lcm.metrics.lz) stays the reference implementation. `lz76_fast` is an
exact C port of the same Kaspar & Schuster loop (compiled with the system C compiler into a cache dir at first use, loaded
with ctypes). If no compiler or compiled library is available it falls back to the reference, so outputs are identical
either way. `pci_from_binary_fast`, `normalized_lz_fast` and `pci_from_z_fast` repeat the frozen functions line for line,
only calling lz76_fast instead of lz76. Used only from v1.2 code paths (scripts/pilot_v12.py, scripts/run_battery_v12.py).
"""
from __future__ import annotations
import ctypes, hashlib, math, os, shutil, subprocess, tempfile
from pathlib import Path
import numpy as np

from .lz import lz76, binary_entropy
from .pci import PCIResult, MIN_P_SIG

_C_SRC = r"""
#include <stdint.h>
/* Exact C port of lcm.metrics.lz.lz76 (Kaspar & Schuster 1987), same control flow and indices. */
int64_t lz76_u8(const uint8_t *s, int64_t n) {
    if (n == 0) return 0;
    if (n == 1) return 1;
    int64_t i = 0, k = 1, l = 1, c = 1, k_max = 1;
    for (;;) {
        if (s[i + k - 1] == s[l + k - 1]) {
            k += 1;
            if (l + k > n) { c += 1; break; }
        } else {
            if (k > k_max) k_max = k;
            i += 1;
            if (i == l) {
                c += 1;
                l += k_max;
                if (l + 1 > n) break;
                i = 0; k = 1; k_max = 1;
            } else {
                k = 1;
            }
        }
    }
    return c;
}
"""

_LIB = None
_TRIED = False
BACKEND = "reference"


def _cache_dir() -> Path:
    return Path(os.environ.get("LCM_LZ_CACHE", Path(tempfile.gettempdir()) / "lcm_lz_v12"))


def _load():
    global _LIB, _TRIED, BACKEND
    _TRIED = True
    if os.environ.get("LCM_LZ_REFERENCE_ONLY") == "1":
        BACKEND = "reference (forced)"
        return None
    try:
        cd = _cache_dir(); cd.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256(_C_SRC.encode()).hexdigest()[:16]
        lib_p = cd / f"lz76_v12_{h}.dylib"
        if not lib_p.exists():
            cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
            if cc is None:
                BACKEND = "reference (no C compiler)"
                return None
            src_p = cd / f"lz76_v12_{h}.c"
            src_p.write_text(_C_SRC)
            tmp = cd / f"lz76_v12_{h}.{os.getpid()}.tmp"
            subprocess.run([cc, "-O3", "-shared", "-fPIC", "-o", str(tmp), str(src_p)], check=True,
                           capture_output=True, timeout=120)
            os.replace(tmp, lib_p)
        lib = ctypes.CDLL(str(lib_p))
        lib.lz76_u8.restype = ctypes.c_int64
        lib.lz76_u8.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_int64]
        _LIB = lib
        BACKEND = "c-ctypes"
    except Exception as e:  # noqa: BLE001  any failure -> reference implementation
        BACKEND = f"reference ({type(e).__name__})"
        _LIB = None
    return _LIB


def lz76_fast(seq) -> int:
    """Same integer as lcm.metrics.lz.lz76(seq)."""
    if not _TRIED:
        _load()
    if _LIB is None:
        return lz76(seq)
    s = np.ascontiguousarray(np.asarray(seq).astype(np.uint8).ravel())
    ptr = s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    return int(_LIB.lz76_u8(ptr, s.size))


def normalized_lz_fast(seq) -> float:
    s = np.asarray(seq).astype(np.uint8).ravel()
    L = s.size
    if L < 2:
        return 0.0
    h = binary_entropy(float(s.mean()))
    if h == 0.0:
        return 0.0
    return lz76_fast(s) * math.log2(L) / (L * h)


def pci_from_binary_fast(B: np.ndarray) -> float:
    B = np.asarray(B).astype(np.uint8)
    if B.ndim != 2 or B.size == 0:
        return 0.0
    order = np.argsort(-B.sum(axis=1), kind="stable")
    return normalized_lz_fast(B[order].T.ravel())


def pci_from_z_fast(Z: np.ndarray, tau: float = 3.0, min_p_sig: float = MIN_P_SIG) -> PCIResult:
    B = np.abs(Z) > tau
    p = float(B.mean())
    pci = float(pci_from_binary_fast(B)) if p >= min_p_sig else 0.0
    return PCIResult(pci=pci, p_sig=p, energy=float((Z ** 2).mean()),
                     n_sources=int(Z.shape[0]), n_time=int(Z.shape[1]))
