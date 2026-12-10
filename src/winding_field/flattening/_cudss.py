"""Small cuDSS 1.0 FP64 SPD binding. Arrays remain owned by the caller."""

import ctypes as ct
from importlib.metadata import distribution

_LIB = None


def library():
    global _LIB
    if _LIB is not None:
        return _LIB
    if distribution("nvidia-cudss-cu12").version != "1.0.0.35":
        raise RuntimeError("CUDA SLIM requires nvidia-cudss-cu12==1.0.0.35")
    for package, path in (
        ("nvidia-cuda-runtime-cu12", "nvidia/cuda_runtime/lib/libcudart.so.12"),
        ("nvidia-cublas-cu12", "nvidia/cublas/lib/libcublasLt.so.12"),
        ("nvidia-cublas-cu12", "nvidia/cublas/lib/libcublas.so.12"),
        ("nvidia-cuda-nvrtc-cu12", "nvidia/cuda_nvrtc/lib/libnvrtc.so.12"),
    ):
        ct.CDLL(str(distribution(package).locate_file(path)), mode=ct.RTLD_GLOBAL)
    lib = ct.CDLL(
        str(distribution("nvidia-cudss-cu12").locate_file("nvidia/cu12/lib/libcudss.so.1"))
    )
    p = ct.c_void_p
    pp = ct.POINTER(p)
    i = ct.c_int
    n = ct.c_int64
    size = ct.c_size_t
    signatures = {
        "cudssCreate": [pp],
        "cudssDestroy": [p],
        "cudssSetStream": [p, p],
        "cudssConfigCreate": [pp],
        "cudssConfigDestroy": [p],
        "cudssConfigSet": [p, i, p, size],
        "cudssDataCreate": [p, pp],
        "cudssDataDestroy": [p, p],
        "cudssDataGet": [p, p, i, p, size, ct.POINTER(size)],
        "cudssMatrixCreateCsr": [pp, n, n, n, p, p, p, p, i, i, i, i, i, i],
        "cudssMatrixCreateDn": [pp, n, n, n, p, i, i],
        "cudssMatrixDestroy": [p],
        "cudssExecute": [p, i, p, p, p, p, p],
    }
    for name, args in signatures.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = i
    _LIB = lib
    return lib


def check(result):
    if result:
        raise RuntimeError(f"cuDSS returned {result}")


class Factor:
    def __init__(self, rows, cols, values, rhs, solution, stream):
        self.lib = library()
        self.handle = ct.c_void_p()
        self.config = ct.c_void_p()
        self.data = ct.c_void_p()
        self.matrix = ct.c_void_p()
        self.rhs = ct.c_void_p()
        self.solution = ct.c_void_p()
        self.arrays = (rows, cols, values, rhs, solution)
        try:
            check(self.lib.cudssCreate(ct.byref(self.handle)))
            check(self.lib.cudssSetStream(self.handle, stream.ptr))
            check(self.lib.cudssConfigCreate(ct.byref(self.config)))
            deterministic = ct.c_int(1)
            check(
                self.lib.cudssConfigSet(
                    self.config, 24, ct.byref(deterministic), ct.sizeof(deterministic)
                )
            )
            check(self.lib.cudssDataCreate(self.handle, ct.byref(self.data)))
            n = rhs.size
            check(
                self.lib.cudssMatrixCreateCsr(
                    ct.byref(self.matrix),
                    n,
                    n,
                    cols.size,
                    rows.data.ptr,
                    None,
                    cols.data.ptr,
                    values.data.ptr,
                    10,
                    10,
                    1,
                    3,
                    2,
                    0,
                )
            )
            check(self.lib.cudssMatrixCreateDn(ct.byref(self.rhs), n, 1, n, rhs.data.ptr, 1, 0))
            check(
                self.lib.cudssMatrixCreateDn(
                    ct.byref(self.solution), n, 1, n, solution.data.ptr, 1, 0
                )
            )
            self.execute(3)
            self.check_info()
        except BaseException:
            self.close()
            raise

    def execute(self, phase):
        check(
            self.lib.cudssExecute(
                self.handle, phase, self.config, self.data, self.matrix, self.solution, self.rhs
            )
        )

    def check_info(self):
        info = ct.c_int()
        written = ct.c_size_t()
        check(
            self.lib.cudssDataGet(
                self.handle, self.data, 0, ct.byref(info), ct.sizeof(info), ct.byref(written)
            )
        )
        if info.value:
            raise RuntimeError(f"cuDSS numerical error {info.value}")

    def close(self):
        for key in ("matrix", "rhs", "solution"):
            p = getattr(self, key, None)
            if p and p.value:
                self.lib.cudssMatrixDestroy(p)
                setattr(self, key, ct.c_void_p())
        if self.data.value:
            self.lib.cudssDataDestroy(self.handle, self.data)
            self.data = ct.c_void_p()
        if self.config.value:
            self.lib.cudssConfigDestroy(self.config)
            self.config = ct.c_void_p()
        if self.handle.value:
            self.lib.cudssDestroy(self.handle)
            self.handle = ct.c_void_p()
