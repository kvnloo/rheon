"""Factored storage for wide geometric displacement fields."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import blocks


@dataclass(frozen=True, eq=False)
class Velocity:
    """A real two-dimensional field stored as ``left @ right.T``.

    Optional index maps repeat observed positions without repeating factors.
    ``right`` on a fitted field shares storage with the projection axes.
    Indexing or taking a product returns only the requested values. Use
    ``toarray()`` explicitly if the whole field fits in memory.
    """

    left: np.ndarray
    right: np.ndarray
    rows: np.ndarray | None = None
    columns: np.ndarray | None = None

    __array_priority__ = np.empty(0).__array_priority__ + 1
    dtype = np.dtype(float)
    ndim = 2

    @property
    def shape(self):
        return (
            len(self.left if self.rows is None else self.rows),
            len(self.right if self.columns is None else self.columns),
        )

    @property
    def nbytes(self):
        """Array bytes, including both factors even if shared."""
        arrays = (self.left, self.right, self.rows, self.columns)
        return sum(a.nbytes for a in arrays if a is not None)

    @property
    def T(self):
        return Velocity(self.right, self.left, self.columns, self.rows)

    def __len__(self):
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        raise TypeError("Select a slice of velocity_ or call velocity_.toarray() explicitly")

    def __getitem__(self, key):
        n, d = self.shape
        ix = np.arange(n) if self.rows is None else self.rows
        iy = np.arange(d) if self.columns is None else self.columns
        rows = np.broadcast_to(ix[:, None], (n, d))[key]
        cols = np.broadcast_to(iy, (n, d))[key]
        result = np.empty(rows.shape, dtype=np.float64)
        for sl in blocks(result.size, max(1, 2 * self.left.shape[1])):
            a = self.left[rows.flat[sl]]
            b = self.right[cols.flat[sl]]
            result.flat[sl] = np.einsum("ij,ij->i", a, b)
        return result[()]

    def toarray(self) -> np.ndarray:
        """Materialize the complete dense displacement matrix."""
        n, d = self.shape
        out = np.empty((n, d), dtype=np.float64)
        rank = max(1, self.left.shape[1])
        for i in blocks(n, d + rank):
            a = self.left[i if self.rows is None else self.rows[i]]
            for j in blocks(d, rank):
                b = self.right[j if self.columns is None else self.columns[j]]
                out[i, j] = a @ b.T
        return out

    def __matmul__(self, vector):
        """Apply the field to one or more real feature contrasts."""
        if np.iscomplexobj(vector):
            raise TypeError("Use real feature contrasts")
        x = np.asarray(vector, dtype=float)
        _, d = self.shape
        if x.ndim not in (1, 2) or len(x) != d:
            raise ValueError(f"Expected {d} rows in the right operand")
        shift = np.frexp(np.max(abs(x), axis=0, initial=0.0))[1]
        scaled = np.ldexp(x, -shift)
        if np.any((x != 0.0) & (abs(scaled) < np.finfo(float).tiny)):
            scaled = np.ldexp(x.astype(np.longdouble), -shift)
        if self.columns is not None:
            total = np.zeros((len(self.right),) + x.shape[1:], dtype=scaled.dtype)
            np.add.at(total, self.columns, scaled)
            scaled = total
        reduced = self.right.T @ scaled
        result = self.left @ reduced
        np.ldexp(result, shift, out=result)
        result = np.asarray(result, dtype=float)
        return result if self.rows is None else result[self.rows]

    def __rmatmul__(self, x):
        return (self.T @ np.asarray(x).T).T
