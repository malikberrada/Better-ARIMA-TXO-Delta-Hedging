"""ctypes C ABI and optional NVIDIA Driver API. No CUDA SDK headers needed at run time."""

import ctypes as ct
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = ct.c_void_p
I = ct.c_int
U = ct.c_uint64


def check(code, label):
    if code:
        raise RuntimeError(f"{label} returned {code}")


def _windows_nvrtc_pair(bin_dir, major=12, minor=9):
    """Use only the standard pair. The Windows wheel also ships an unpaired .alt.dll."""
    folder = Path(bin_dir).resolve()
    compiler = folder / "nvrtc64_120_0.dll"
    builtins = folder / f"nvrtc-builtins64_{major}{minor}.dll"
    missing = [str(path) for path in (compiler, builtins) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "NVRTC standard DLLs missing: "
            + ", ".join(missing)
            + ". Check nvidia-cuda-nvrtc-cu12==12.9.86 in the active Python environment."
        )
    return compiler, builtins


def _windows_nvrtc_bin(dist):
    # Derive the directory from the installed wheel, never the first DLL in RECORD.
    if dist is not None:
        return Path(dist.locate_file("nvidia/cuda_nvrtc/bin")).resolve()
    base = os.environ.get("CUDA_PATH")
    if not base:
        raise RuntimeError(
            "Install Better-ARIMA with [cuda] in this Python environment."
        )
    return (Path(base) / "bin").resolve()


@contextmanager
def _nvrtc(*, diagnostic=False):
    try:
        dist = distribution("nvidia-cuda-nvrtc-cu12")
    except PackageNotFoundError:
        dist = None
    if os.name != "nt":
        path = (
            dist.locate_file("nvidia/cuda_nvrtc/lib/libnvrtc.so.12")
            if dist is not None
            else "libnvrtc.so.12"
        )
        if diagnostic:
            print("NVRTC", str(path), flush=True)
        yield ct.CDLL(str(path))
        return
    folder = _windows_nvrtc_bin(dist)
    if not folder.is_dir():
        raise FileNotFoundError(f"NVRTC directory missing: {folder}")
    with os.add_dll_directory(str(folder)):
        # The pip package is pinned to CUDA 12.9. If a standalone 12.x toolkit
        # is used, query the standard compiler for its matching builtins version.
        if dist is None:
            compiler = folder / "nvrtc64_120_0.dll"
            if not compiler.is_file():
                raise FileNotFoundError(
                    f"Standard NVRTC 12 compiler missing: {compiler}"
                )
            lib = ct.CDLL(str(compiler))
            a, b = I(), I()
            check(lib.nvrtcVersion(ct.byref(a), ct.byref(b)), "nvrtcVersion")
            compiler, support = _windows_nvrtc_pair(folder, a.value, b.value)
        else:
            compiler, support = _windows_nvrtc_pair(folder)
        if diagnostic:
            print("NVRTC", compiler, flush=True)
            print("NVRTC builtins", support, flush=True)
        # Preload the exact sibling by absolute path and keep it alive until
        # nvrtcDestroyProgram. No process-wide PATH changes or renamed DLLs.
        builtins_handle = ct.CDLL(str(support))
        if dist is not None:
            lib = ct.CDLL(str(compiler))
        try:
            yield lib
        finally:
            del builtins_handle


def compile_ptx(arch=86, *, diagnostic=False):
    """Compile PTX with the selected NVRTC runtime and its matching builtins."""
    with _nvrtc(diagnostic=diagnostic) as lib:
        return _compile_program(lib, arch)


def _compile_program(lib, arch):
    src = (HERE / "kernels.cu").read_bytes()
    prog = P()
    check(
        lib.nvrtcCreateProgram(ct.byref(prog), src, b"kernels.cu", 0, None, None),
        "nvrtcCreateProgram",
    )
    opts = [
        b"--std=c++17",
        f"--gpu-architecture=compute_{int(arch)}".encode(),
        b"--fmad=false",
    ]
    try:
        code = lib.nvrtcCompileProgram(
            prog, len(opts), (ct.c_char_p * len(opts))(*opts)
        )
        n = ct.c_size_t()
        if code:
            lib.nvrtcGetProgramLogSize(prog, ct.byref(n))
            log = ct.create_string_buffer(n.value)
            lib.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(f"NVRTC {code}: " + log.value.decode(errors="replace"))
        check(lib.nvrtcGetPTXSize(prog, ct.byref(n)), "nvrtcGetPTXSize")
        ptx = ct.create_string_buffer(n.value)
        check(lib.nvrtcGetPTX(prog, ptx), "nvrtcGetPTX")
        return ptx.value
    finally:
        lib.nvrtcDestroyProgram(ct.byref(prog))


class CUDA:
    def __init__(self, device):
        self.lib = ct.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        self.call("cuInit", 0)
        self.dev = I()
        self.call("cuDeviceGet", ct.byref(self.dev), device)
        major, minor = I(), I()
        self.call("cuDeviceGetAttribute", ct.byref(major), 75, self.dev)
        self.call("cuDeviceGetAttribute", ct.byref(minor), 76, self.dev)
        self.arch = 10 * major.value + minor.value
        # Forward JIT works also on newer boards.
        ptx = compile_ptx(min(self.arch, 89))
        self.ctx = P()
        self.mod = P()
        self.fun = P()
        self.call("cuDevicePrimaryCtxRetain", ct.byref(self.ctx), self.dev)
        self.call("cuCtxPushCurrent_v2", self.ctx)
        try:
            self.call("cuModuleLoadData", ct.byref(self.mod), ptx)
            self.call("cuModuleGetFunction", ct.byref(self.fun), self.mod, b"run")
        finally:
            self.call("cuCtxPopCurrent_v2", ct.byref(P()))

    def call(self, name, *args):
        check(getattr(self.lib, name)(*args), name)

    def execute(self, op, x, y, b, m):
        self.call("cuCtxPushCurrent_v2", self.ctx)
        ptrs = []
        try:
            for a in (x, y, b):
                ptr = U()
                self.call("cuMemAlloc_v2", ct.byref(ptr), ct.c_size_t(a.nbytes))
                ptrs.append(ptr)
                if a is not y:
                    self.call(
                        "cuMemcpyHtoD_v2", ptr, P(a.ctypes.data), ct.c_size_t(a.nbytes)
                    )
            vals = [I(op), I(len(x)), I(x.shape[1]), I(y.shape[1]), I(m), *ptrs]
            a = (P * len(vals))(*(ct.addressof(v) for v in vals))
            self.call(
                "cuLaunchKernel",
                self.fun,
                (len(x) + 127) // 128,
                1,
                1,
                128,
                1,
                1,
                0,
                None,
                a,
                None,
            )
            self.call(
                "cuMemcpyDtoH_v2", P(y.ctypes.data), ptrs[1], ct.c_size_t(y.nbytes)
            )
        finally:
            for ptr in ptrs:
                self.lib.cuMemFree_v2(ptr)
            self.call("cuCtxPopCurrent_v2", ct.byref(P()))

    def close(self):
        if self.ctx.value:
            self.call("cuCtxPushCurrent_v2", self.ctx)
            try:
                self.call("cuModuleUnload", self.mod)
            finally:
                self.call("cuCtxPopCurrent_v2", ct.byref(P()))
                self.call("cuDevicePrimaryCtxRelease_v2", self.dev)
                self.ctx = P()


class Engine:
    """Use as a context manager. CUDA never silently falls back in explicit mode."""

    def __init__(self, device="auto", workers=0, ordinal=0):
        if device not in ("cpu", "auto", "cuda"):
            raise ValueError(device)
        self.gpu = None
        self.reason = ""
        if device != "cpu":
            try:
                self.gpu = CUDA(ordinal)
            except Exception as exc:
                if device == "cuda":
                    raise
                self.reason = str(exc)
        self.device = "cuda" if self.gpu else "cpu"
        self.workers = workers or min(12, os.cpu_count() or 1)
        if self.gpu is None:
            lib = ct.CDLL(
                str(HERE / ("_engine.dll" if os.name == "nt" else "_engine.so"))
            )
            self.run = lib.run
            self.run.argtypes = [I] * 5 + [P] * 3
            self.run.restype = None
            self.pool = ThreadPoolExecutor(max_workers=self.workers)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if self.gpu:
            self.gpu.close()
        else:
            self.pool.shutdown()

    def evaluate(self, op, x, tab=None):
        if op not in range(6):
            raise ValueError("Unknown operation")
        x = np.require(x, dtype="d", requirements=["C", "A"])
        if (
            x.ndim != 2
            or x.shape[1] != (6, 6, 10, 7, 13, 13)[op]
            or not np.isfinite(x).all()
        ):
            raise ValueError("Bad native input")
        b = np.require(
            [0.0] if tab is None else tab, dtype="d", requirements=["C", "A"]
        )
        if b.size == 0 or not np.isfinite(b).all():
            raise ValueError("Invalid auxiliary table")
        if op == 3:
            if (
                b.ndim != 3
                or b.shape[2] != 7
                or np.any(
                    (x[:, 6] < 0)
                    | (x[:, 6] >= b.shape[0])
                    | (np.floor(x[:, 6]) != x[:, 6])
                )
            ):
                raise ValueError("Scenario index or dimensions")
            m = b.shape[1]
        else:
            m = b.size
        if op in (4, 5) and (tab is None or b.ndim != 1):
            raise ValueError("Expected return vector")
        width = (7, 7, 7, 2, 1, 1 + 4 * m)[op]
        if max(len(x) * width, width, b.size, x.size) >= 2**31:
            raise OverflowError("Split the batch")
        y = np.empty((len(x), width), dtype="d")
        if len(x) == 0:
            return y
        if self.gpu:
            self.gpu.execute(op, x, y, b, m)
        else:

            def work(pair):
                u, v = pair
                self.run(
                    op,
                    len(u),
                    x.shape[1],
                    width,
                    m,
                    u.ctypes.data,
                    v.ctypes.data,
                    b.ctypes.data,
                )

            if len(x) >= (20 if op == 4 else 3000) and self.workers > 1:
                list(
                    self.pool.map(
                        work,
                        zip(
                            np.array_split(x, self.workers),
                            np.array_split(y, self.workers),
                        ),
                    )
                )
            else:
                work((x, y))
        if not np.isfinite(y).all():
            raise FloatingPointError("native result not finite")
        return y
