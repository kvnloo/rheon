"""A reversible layout for the successive matrices of a single motion graph.

Keep a normalized device matrix and one signed byte per edge instead
of another full sparse graph on the host. Before discarding the host
matrix, prove on every entry that both divisions and the stored suffix
recover the original word. If either solver layout might fit on the
host the ordinary sparse path still makes that decision.
"""
from __future__ import annotations

from contextlib import contextmanager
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

    def saved_transition(self):
        # Only branchpoint extraction still used the host indices.
        # Release them before decoding either representation of P.
        self.__dict__.pop('links', None)
        if 'p' not in vars(self):
            try:
                table = _archive(self.walk, self.degree)
                if table is not None:
                    return table
            except self.walk.cp.cuda.memory.OutOfMemoryError:
                pass
        return self.p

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


@contextmanager
def hold_scores(graph, projection):
    """Lend a released arrival matrix's space to the unused training rows.

    The private projection has no reader between the last boundary
    query and the displacement field. Stage only an owned matrix that
    fits inside the sparse operator just released by the caller.
    """
    saved = None
    if (isinstance(graph, Resident) and graph.transfer() is not None and
            type(projection.scores) is np.ndarray and projection.scores.flags.owndata and
            projection.scores.flags.c_contiguous and projection.scores.dtype == np.float64 and
            projection.scores.nbytes <= graph.transfer().csr_bytes):
        try:
            with _workspace(graph.cp):
                saved = device.upload(graph.cp, projection.scores)
        except graph.cp.cuda.memory.OutOfMemoryError:
            pass
    if saved is None:
        yield
        return
    projection.scores = saved
    try:
        yield
    finally:
        projection.scores = saved.get()


class _Paired:
    """A frozen transition matrix. Decode without a GPU or the observations.

    In a sorted row i, higher-numbered neighbors occupy its suffix. For
    each of these edges store P_ij, the name j, the reverse slot in
    row j and the signed distance, in floating-point words, from
    (P_ij / scale_i) * scale_j to P_ji. Both rounded operations are
    verified during encoding. No probability is requantized.
    """
    def __init__(self, ptr, upper, inverse, record, source, bits, shift):
        self.shape = (len(inverse),)*2
        self.storage = ptr, upper, inverse, record, source
        self.bits, self.shift = bits, shift

    def __matmul__(self, x):
        return self.tocsr() @ x

    @property
    def nbytes(self):
        arrays = self.storage
        if not isinstance(arrays, tuple):
            arrays = arrays.indptr, arrays.indices, arrays.data
        return sum(a.nbytes for a in arrays)

    def tocsr(self):
        from .geometry import rows_per_block

        # A caller explicitly asking for the full graph receives the
        # same CSR that an uncompressed fit would have kept. Only then
        # relinquish the compact representation, never retain both.
        storage = self.storage
        if not isinstance(storage, tuple):
            return storage
        ptr, upper, inverse, record, source = storage
        n = len(inverse)
        col = np.empty(int(ptr[-1]), np.int32)
        data = np.empty(len(col), np.float64)
        first = 0
        while first < n:
            goal = int(upper[first]) + rows_per_block(7)
            stop = max(first+1, upper.searchsorted(goal, side='right')-1)
            sl = slice(upper[first], upper[stop])
            i = np.repeat(np.arange(first,stop,dtype=np.int32), np.diff(upper[first:stop+1]))
            key = record[sl]
            j = (key & ((1<<self.bits)-1)).astype(np.int32)
            a = ptr[i+1]-upper[i+1]+np.arange(sl.start,sl.stop,dtype=np.int32)
            b = ptr[j]+((key >> self.bits) & ((1 << (self.shift-self.bits))-1)).astype(np.int32)
            v = source[sl]
            col[a], data[a] = j, v
            r = v/inverse[i]
            r *= inverse[j]
            r.view(np.int64)[:] += key.view(np.int32) >> self.shift
            col[b], data[b] = i, r
            first = stop
        matrix = sparse.csr_matrix((data, col, ptr), shape=self.shape)
        self.storage = matrix
        return matrix


def _archive(walk, degree):
    cp, n = walk.cp, len(degree)
    if (n < 2 or walk.shape != (n,n) or walk.large or not len(walk.col) or
            len(walk.col)%2 or walk.data.dtype != cp.float64 or
            walk.ptr.dtype != cp.int32 or walk.col.dtype != cp.int32):
        return None
    ptr = walk.ptr.get()
    length = np.diff(ptr)
    if ptr[0] != 0 or ptr[-1] != len(walk.col) or length.min()<0:
        return None
    bits = (n-1).bit_length()
    shift = bits + (int(length.max())-1).bit_length()
    if shift >= 32:
        return None
    with _workspace(cp):
        fail = cp.zeros(1, cp.int32)
        cells = cp.empty(n, cp.int32)
        _run('upper', walk.ptr, walk.col, cells, fail, n=n)
        target = np.empty(n+1, np.int32);target[0] = 0
        np.cumsum(cells.get(), out=target[1:])
        size = int(target[n])
        if fail.get()[0] or size*2 != len(walk.col):
            return None
        inverse = 1./degree
        key, source = cp.empty(size, cp.uint32), cp.empty(size, cp.float64)
        _run('record_edges', walk.ptr, walk.col, walk.data, device.upload(cp,target,np.int32),
             device.upload(cp,inverse), key, source, fail, np.int32(bits), np.int32(shift), n=n)
        if fail.get()[0]:
            return None
        return _Paired(ptr, target, inverse, key.get(), source.get(), bits, shift)
