"""Contiguous dynamically growing columns for a dense device basis."""
from __future__ import annotations


def _check(result):
    if result[0]:
        raise RuntimeError(f"CUDA allocation failed: {result[0]}")
    return result[1] if len(result) == 2 else None


class Columns:
    """Own append-only pages of a column-major array on one device."""

    def __init__(self, cp, rows):
        from cuda.bindings import driver as drv

        self.cp, self.rows, self.api = cp, rows, drv
        self.id = cp.cuda.runtime.getDevice()
        prop = drv.CUmemAllocationProp()
        prop.type = drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = self.id
        flag = drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
        self.grain = _check(drv.cuMemGetAllocationGranularity(prop, flag))
        access = drv.CUmemAccessDesc()
        access.location.type = prop.location.type
        access.location.id = self.id
        access.flags = drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        self.access, self.prop = access, prop
        self.extents = []
        # Reserve addresses for at most a square basis or a whole
        # device, whichever is smaller. No storage is committed here.
        full = (rows*rows*8 + self.grain-1)//self.grain * self.grain
        self.capacity = min(full, cp.cuda.runtime.memGetInfo()[1] // self.grain * self.grain)
        self.length = 0
        self.pointer = int(_check(drv.cuMemAddressReserve(self.capacity, 0, 0, 0)))

    def array(self, count):
        cp = self.cp
        if cp.cuda.runtime.getDevice() != self.id:
            raise ValueError('Device changed while extending a basis')
        target = ((self.rows*count*8 + self.grain-1)//self.grain)*self.grain
        if target > self.capacity:
            raise MemoryError('Basis is larger than the whole device')
        if target > self.length:
            self._extend(target)
        mem = cp.cuda.UnownedMemory(self.pointer, self.length, self, device_id=self.id)
        return cp.ndarray((self.rows, count), dtype=cp.float64, order='F',
                          memptr=cp.cuda.MemoryPointer(mem, 0))

    def _extend(self, target):
        drv = self.api
        delta = target-self.length
        base = self.pointer+self.length
        handle = _check(drv.cuMemCreate(delta, self.prop, 0))
        try:
            _check(drv.cuMemMap(base, delta, 0, handle, 0))
        finally:
            _check(drv.cuMemRelease(handle))
        try:
            _check(drv.cuMemSetAccess(base, delta, [self.access], 1))
        except BaseException:
            _check(drv.cuMemUnmap(base, delta))
            raise
        self.extents.append((base, delta))
        self.length = target

    def _release(self):
        if not getattr(self, 'pointer', 0):
            return
        with self.cp.cuda.Device(self.id):
            self.cp.cuda.runtime.deviceSynchronize()
            for base, size in self.extents:
                _check(self.api.cuMemUnmap(base, size))
            _check(self.api.cuMemAddressFree(self.pointer, self.capacity))
            self.pointer = self.length = 0

    def __del__(self):
        self._release()


def reserve(cp, n):
    """A growable span if available; otherwise use the ordinary CuPy pool."""
    if cp.get_default_memory_pool().get_limit():
        return None
    try:
        return Columns(cp, n)
    except (ImportError, AttributeError, RuntimeError, MemoryError):
        return None


def rotate(cp, basis, v, *, restart):
    """Rotate contiguous columns using a strip of temporary output.

    A rotation reads and writes the same rows only, so staging a strip
    before each assignment is sufficient even for an in-place restart.
    The inner product spans every column, in the original order.
    """
    import numpy as np

    from .device import upload
    from .geometry import rows_per_block

    n, k = basis.shape
    width = v.shape[1]
    if not (basis.flags.f_contiguous and basis.dtype == cp.float64 and k == len(v)):
        raise ValueError('Expected a column-contiguous basis')
    rows = min(n, rows_per_block(width))
    if not restart:
        out = np.empty((n, width), dtype=np.float64, order='F')
    b = upload(cp, v)
    tmp = cp.empty((rows, width))
    handle = cp.cuda.device.get_cublas_handle()
    one, zero = np.array(1.), np.array(0.)
    for lo in range(0, n, rows):
        hi = min(n, lo+rows)
        # Column-major BLAS writes C.T = v.T @ basis.T. The stride
        # from one input column to the next remains n, not hi-lo.
        cp.cuda.cublas.dgemm(handle, 0, 1, width, hi-lo, k,
                              one.ctypes.data, b.data.ptr, width,
                              basis.data.ptr + lo*8, n,
                              zero.ctypes.data, tmp.data.ptr, width)
        if restart:
            basis[lo:hi, :width] = tmp[:hi-lo]
        else:
            out[lo:hi] = tmp[:hi-lo].get()
    if not restart:
        return out
