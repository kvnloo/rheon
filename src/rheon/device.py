"""Local double-precision sparse actions for iterative solves."""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import LinearOperator

from .geometry import BLOCK_BYTES


def action(matrix, device):
    """Keep small matrices on the host; preserve the same CSR entries.

    The solver recurrences, their stopping tests and checks of the physical
    equations run on the host in either case. On the device each row has
    a separate reduction, with no competing writes from other rows.
    No process-wide precision or determinism settings change.
    """
    stored = matrix.data.nbytes + matrix.indices.nbytes
    if device != "cuda" or stored <= BLOCK_BYTES:
        return matrix
    import torch

    operator = matrix.tocsr()
    values = torch.as_tensor(operator.data, dtype=torch.float64, device="cuda")
    index = torch.as_tensor(operator.indices, dtype=torch.long, device="cuda")
    offsets = torch.as_tensor(operator.indptr, dtype=torch.long, device="cuda")

    def apply(x):
        v = torch.as_tensor(np.ascontiguousarray(x).reshape(-1), dtype=torch.float64,
                            device="cuda")
        products = v.index_select(0, index)
        products.mul_(values)
        y = torch.segment_reduce(products, "sum", offsets=offsets)
        return y.cpu().numpy()

    return LinearOperator(matrix.shape, matvec=apply, dtype=float)
