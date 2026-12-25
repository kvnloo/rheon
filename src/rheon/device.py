"""Products of a sparse matrix with a block of vectors, on all cores or on the device."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
from scipy import sparse


def cores() -> int:
    """Threads to use: as many as OMP_NUM_THREADS says, otherwise as many as this process may run on."""
    from joblib import cpu_count

    wanted = os.environ.get("OMP_NUM_THREADS", "").split(",")[0]
    return max(1, int(wanted)) if wanted.isdigit() else cpu_count()


def to_cuda_csr(matrix):
    """Upload a SciPy CSR matrix as a CUDA float64 sparse CSR tensor using int32 indices when safe."""
    import torch

    mat = matrix.tocsr()
    itype = torch.int32 if (mat.nnz < (1 << 31) - 1 and max(mat.shape) < (1 << 31) - 1) else torch.int64
    return torch.sparse_csr_tensor(
        torch.as_tensor(mat.indptr, dtype=itype, device="cuda"),
        torch.as_tensor(mat.indices, dtype=itype, device="cuda"),
        torch.as_tensor(mat.data, dtype=torch.float64, device="cuda"),
        size=mat.shape,
        dtype=torch.float64,
        device="cuda",
    )


class action:
    """`action(matrix, device) @ x` equals `matrix @ x`: every entry is a sum over one row."""

    def __init__(self, matrix, device):
        self.matrix = matrix = matrix.tocsr()
        self.shape, self.parts, self.pool, self.torch, self.csr = matrix.shape, None, None, None, None
        stored = matrix.data.nbytes + matrix.indices.nbytes
        threads = cores()
        if device == "cuda" and stored > (8 << 20):
            import torch

            self.torch = torch
            self.csr = to_cuda_csr(matrix)
        # Below a megabyte a product takes less time than handing it to other threads.
        elif threads > 1 and stored > (1 << 20):
            cut = np.searchsorted(matrix.indptr, np.linspace(0, matrix.nnz, threads + 1))
            cut[0], cut[-1] = 0, matrix.shape[0]
            self.parts = [_rows(matrix, a, b) for a, b in zip(cut[:-1], cut[1:]) if b > a]
            self.pool = ThreadPoolExecutor(len(self.parts))

    def __matmul__(self, x):
        if self.csr is not None:
            torch = self.torch
            with torch.no_grad():
                arr = np.ascontiguousarray(x, dtype=np.float64)
                is_1d = arr.ndim == 1
                v = torch.as_tensor(arr[:, None] if is_1d else arr, dtype=torch.float64, device="cuda")
                y = torch.sparse.mm(self.csr, v).cpu().numpy()
                return y[:, 0] if is_1d else y
        if self.pool is None:
            return self.matrix @ x
        x = np.ascontiguousarray(x)
        return np.concatenate(list(self.pool.map(lambda part: part @ x, self.parts)))


def _rows(matrix, a, b):
    """Rows a to b of a matrix, sharing its memory."""
    start, end = matrix.indptr[a], matrix.indptr[b]
    return sparse.csr_matrix((matrix.data[start:end], matrix.indices[start:end], matrix.indptr[a:b + 1] - start), shape=(b - a, matrix.shape[1]), copy=False)
