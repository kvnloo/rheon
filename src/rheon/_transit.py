"""A reversible layout for the successive matrices of a single motion graph.

Keep a normalized device matrix and one signed byte per edge instead
of another full sparse graph on the host. Before discarding the host
matrix, prove on every entry that both divisions and the stored suffix
recover the original word. If either solver layout might fit on the
host the ordinary sparse path still makes that decision.
"""
from __future__ import annotations

from functools import cached_property, lru_cache
from importlib.resources import files

import numpy as np
from scipy import sparse

from . import device, graph
from ._cosine import _workspace
from .solve import iterative_shift


@lru_cache(None)
def _module():
    import cupy as cp

    code = files(__package__).joinpath('_transit.cu').read_text(encoding='utf-8')
    return cp.RawModule(code=code, options=('--std=c++17',))


def _run(name, *args, n):
    _module().get_function(name)(((n+3)//4,), (128,), (*args, np.int32(n)))


def _copy(op):
    """New values sharing the same immutable row and column indices."""
    out = device.DeviceCSR.__new__(device.DeviceCSR)
    out.ptr, out.col, out.large = op.ptr, op.col, op.large
    out.cp, out.shape = op.cp, op.shape
    out.data = op.cp.empty_like(op.data)
    return out


class _Tape:
    """The normalized product and enough information to undo both scales."""

    def __init__(self, cp, weight, degree):
        self.cp, self.n = cp, len(degree)
        self.h = h = device.Connected.__new__(device.Connected)
        device.DeviceCSR.__init__(h, cp, weight)
        h.indptr, h.indices = weight.indptr, h.col
        h.has_canonical_format = weight.has_canonical_format
        h.dtype = h.data.dtype
        self._encode(1. / np.sqrt(degree), True)

    def _encode(self, inverse, symmetric):
        cp, h = self.cp, self.h
        self.inv, self.symmetric = inverse, symmetric
        self.suffix = cp.empty(len(h.col), cp.int8)
        fail = cp.zeros(1, cp.int32)
        _run('encode_transfer', h.ptr, h.col, h.data, device.upload(cp, self.inv),
             self.suffix, fail, np.int32(symmetric), n=self.n)
        self.safe = not fail.get()[0]

    def transition(self, degree):
        # Never overwrite the previous operator: an outstanding reader
        # may still hold it, or the second scale may lose too many bits.
        walk = _Tape.__new__(_Tape)
        walk.cp, walk.n = self.cp, self.n
        walk.h = self.restore()
        walk._encode(1. / degree, False)
        return walk

    def read(self):
        """CPU recovery needs no new device memory, even after a failed allocation."""
        w = self.h.host()
        offset = self.suffix.get()
        for rows, edges in graph.edge_blocks(w, 2):
            sizes = np.diff(w.indptr[rows.start:rows.stop+1])
            x = w.data[edges]
            x /= np.repeat(self.inv[rows], sizes)
            if self.symmetric:
                x /= self.inv[w.indices[edges]]
            x.view(np.uint64)[:] += offset[edges].astype(np.uint64)
        return w

    def restore(self):
        h = self.h
        w = _copy(h)
        _run('decode_transfer', h.ptr, h.col, h.data, device.upload(self.cp, self.inv),
             self.suffix, w.data, np.int32(self.symmetric), n=self.n)
        return w


class Resident(graph.StagedTransfer):
    """The device owns the affinity; a host reader receives an independent copy."""

    def __init__(self, g, tape):
        self.degree, self.components, self.stride = g.degree, g.components, g.stride
        self.indptr = tape.h.indptr
        self.cp, self.tape = tape.cp, tape

    @property
    def weight(self):
        return self.tape.read()

    def for_modes(self, device):
        if self.tape.symmetric and device == 'cuda':
            return self.tape.h
        return super().for_modes(device)

    def shift(self, scale):
        """After forming the shifted system, recover the original affinity."""
        if not self.tape.symmetric:
            return None
        try:
            with _workspace(self.cp):
                shifted = self.tape.h._shift(np.ones(len(self.degree)), scale)
                if shifted is not None:
                    image = self.tape.transition(self.degree)
                    if image.safe:
                        self.tape = image
                        return shifted
        except self.cp.cuda.memory.OutOfMemoryError:
            pass
        return None

    def transfer(self):
        return None if self.tape.symmetric else self.tape.h

    @cached_property
    def p(self):
        walk = self.transfer()
        return graph._transition(self.weight, self.degree) if walk is None else walk.host()

    def row(self, i):
        sl = slice(self.indptr[i], self.indptr[i+1])
        walk = self.transfer()
        if walk is None:
            return self.p.indices[sl], self.p.data[sl]
        return walk.col[sl].get(), walk.data[sl].get()

    def structure(self):
        """Only the edge set is used when linking arms, not its weights."""
        source = self.tape.h
        values = np.broadcast_to(1., len(source.col))
        return sparse.csr_matrix((values, source.col.get(), self.indptr), shape=source.shape)

    def square(self, u):
        """Original flattened dot with no repeated-row or host-column vector."""
        if u.dtype == np.float64 and u.shape == self.degree.shape:
            cp = self.cp
            try:
                with _workspace(cp):
                    w = self.tape.restore()
                    y = cp.empty(len(w.col), cp.float64)
                    _run('changes', w.ptr, w.col, device.upload(cp, u), y, n=len(u))
                    return w.data.get() @ y.get()
            except cp.cuda.memory.OutOfMemoryError:
                pass
        return None

    def for_flow(self):
        walk = self.transfer()
        if walk is None:
            return graph.Transfer(None, self.p, None, self.degree, self.components, self.stride)
        return Final(self, walk)


class Final(graph.Transfer):
    """Materialize the saved transition on the host only after projecting the field."""

    def __init__(self, g, walk):
        self.degree, self.components, self.stride = g.degree, g.components, g.stride
        self.weight = self.symmetric = None
        self.walk = walk

    def displacement(self, u, scores, order, tracts):
        """Form, average and permute the field without a host staging matrix."""
        from .geometry import blocks

        p, n = self.walk, len(u)
        cp = p.cp
        if (scores.ndim != 2 or scores.shape[0] != n or u.shape != (n,) or
                scores.dtype != np.float64 or u.dtype != np.float64 or
                order.shape != (n,) or not np.issubdtype(order.dtype, np.integer) or
                n != len(self.degree) or n != len(tracts.table.cut) or
                np.any(order < 0) or np.any(order >= n) or
                not 0 < scores.size < 1 << 31 or tracts.table.k > 128):
            return None
        try:
            with _workspace(cp):
                t = device.upload(cp, u)
                drift = p @ t - t
                # The sparse product groups terms by the width of a panel.
                # Use the original widths, including the final partial one.
                velocity = cp.empty(scores.shape, cp.float64)
                for sl in blocks(scores.shape[1], n):
                    x = device.upload(cp, scores[:, sl])
                    v = p @ (t[:, None] * x)
                    v -= t[:, None] * (p @ x)
                    v -= drift[:, None] * x
                    velocity[:, sl] = v
                    del v, x
                result = tracts.apply(velocity)
                del velocity
                placed = cp.empty_like(result)
                scatter = _module().get_function('scatter_rows')
                scatter(((scores.size+127)//128,), (128,), (
                    result, device.upload(cp, order, np.int32), placed,
                    np.int32(scores.shape[1]), np.int32(scores.size)))
                return placed.get(), tracts.average(drift.get())
        except cp.cuda.memory.OutOfMemoryError:
            return None

    @cached_property
    def links(self):
        one = np.broadcast_to(1., len(self.walk.col))
        return sparse.csr_matrix((one, self.walk.col.get(), self.walk.ptr.get()), shape=self.walk.shape)

    @cached_property
    def p(self):
        rows = self.links
        return sparse.csr_matrix((self.walk.data.get(), rows.indices, rows.indptr), shape=rows.shape)


def move(cp, g):
    w = g.weight
    if not device.device_product(w.data.nbytes + w.indices.nbytes) or not iterative_shift(w):
        return g
    try:
        with _workspace(cp):
            tape = _Tape(cp, w, g.degree)
            if tape.safe:
                return Resident(g, tape)
    except cp.cuda.memory.OutOfMemoryError:
        pass
    return g
