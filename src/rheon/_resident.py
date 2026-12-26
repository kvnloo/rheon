"""Sufficient products of two walks with only one expanded graph resident.

Store the first walk's centered modes on the host, keep the second on
its device, and reconstruct the first operator once for the last cross
product. A failed numerical attempt never updates the comparison cache.
"""
from __future__ import annotations

import numpy as np

from . import _cuda_modes
from ._cosine import _workspace
from ._mesh import Nominations
from .device import ColumnPowers, _fill, upload
from .geometry import blocks, rows_per_block
from .walk import Summary, probes


class _Unavailable(Exception):
    """The sparse factors cannot represent this request."""


def _buffer(raw, n, d):
    if raw.size < n*d:
        raise _Unavailable
    return raw[:n*d].reshape(n, d)


def _project(modes, vectors, x):
    """Products with the original, not the centered, columns."""
    return (vectors.T @ x).get() + np.outer(modes.mean, x.sum(axis=0).get())


def _scratch(columns, count):
    """Number of extra entries for all the trace panels and one output."""
    n = len(columns.vectors)
    tile = min(count, 32)
    full = count - count % tile
    if len(columns.spare) < n * (full + tile):
        return n*tile
    if len(columns.spare) < n * (count + tile):
        return n*(count - full)
    return 0


class _Sample:
    """Carry the same normal vectors, in generation order, with a shared scratch tile."""

    def __init__(self, h, count, modes, columns, first):
        cp, n = h.cp, modes.n
        generator = np.random.default_rng(0)
        self.panels = []
        self.products = np.empty((len(modes.values), count))
        # A warp covers at most 32 columns of a sparse product. Make
        # complete warps even if a host transfer spans several tiles.
        tile = min(count, 32)
        raw = columns.spare
        if first:
            # The last partial panel is smaller than the shared output.
            # Store the output in the spare columns whenever it and all
            # full panels fit. At most the partial input needs a buffer.
            extra = _scratch(columns, count)
            if extra < n*tile:
                scratch, raw = raw[:n*tile], raw[n*tile:]
            else:
                scratch = cp.empty(n*tile, cp.float64)
        for j in range(0, count, tile):
            width = min(tile, count-j)
            if first and width < tile and extra == n*width:
                x = cp.empty((n, width), cp.float64)
            else:
                x = _buffer(raw, n, width)
            # Keep just one host vector live. A whole device panel goes
            # through each projection and reduction, in generation order.
            for k in range(width):
                z = probes(n, 1, generator=generator)
                if first:
                    # No power is live in this common output panel yet.
                    # Stage one transposed input before the first step.
                    stage = scratch[:z.size].reshape(z.T.shape)
                    stage.set(z.T, stream=cp.cuda.get_current_stream())
                    cp.cuda.get_current_stream().synchronize()
                    x[:, k] = stage[0]
                    del stage
                else:
                    x[:, k] = upload(cp, z.T)[0]
                del z
            self.products[:, j:j+width] = _project(modes, columns.vectors, x)
            if first:
                work = _buffer(scratch, n, width)
                self.panels.append(ColumnPowers(h, h.stationary, x, scratch=work))
                raw = raw[n*width:]

    def go(self, steps):
        return np.column_stack([panel.go(steps) for panel in self.panels])


def _tiles(width, capacity):
    for j in range(0, width, capacity):
        yield slice(j, min(width, j+capacity))


def _width(columns):
    # Two disjoint products in the space released by the eigensolver.
    n = len(columns.vectors)
    pairs = len(columns.spare) // (2*n)
    if not pairs:
        raise _Unavailable
    return min(32, pairs)


def _panels(columns, width):
    n, raw = len(columns.vectors), columns.spare
    return _buffer(raw, n, width), _buffer(raw[n*width:], n, width)


class _Stream:
    """Carry all probes to a proven horizon, one device panel at a time.

    The first view's lifetime never exceeds stride * lifetime(n).
    Compute every moment up to that bound, exposing the same prefixes
    in generation order. Only small arrays of numbers survive a panel.
    """

    def __init__(self, h, count, modes, columns, first):
        from .graph import lifetime

        cp, n = h.cp, modes.n
        steps = max(1, int(np.ceil(modes.stride * lifetime(n)/4)))
        generator = np.random.default_rng(0)
        self.products = np.empty((len(modes.values), count))
        if first:
            self.history = np.empty((2*steps+1, count))
        for sl in _tiles(count, _width(columns)):
            width = sl.stop - sl.start
            x, y = _panels(columns, width)
            stage = y.reshape(-1)[:n]
            for j in range(width):
                sample = probes(n, 1, generator=generator)
                stage.set(sample[:, 0], stream=cp.cuda.get_current_stream())
                cp.cuda.get_current_stream().synchronize()
                x[:, j] = stage
                del sample
            self.products[:, sl] = _project(modes, columns.vectors, x)
            if first:
                power = ColumnPowers(h, h.stationary, x, scratch=y)
                self.history[:, sl] = power.go(steps)
                del power

    def go(self, steps):
        if 2*steps >= len(self.history):
            raise _Unavailable
        return self.history[:2*steps+1]


def _strips(cp, comparison, columns):
    """Read the very same exposure and center columns, in bounded storage."""
    instrument = comparison.prepared[1]
    width = _width(columns)
    table = instrument.table
    if table is not None:
        for j, transform in enumerate(table.maps):
            d, n = len(transform)-1, comparison.n
            order = upload(cp, np.arange(1, d+1))
            coeff = upload(cp, transform)
            for sl in _tiles(transform.shape[1], width):
                x, y = _panels(columns, sl.stop-sl.start)
                for part in blocks(n, d+width):
                    phase = upload(cp, table.phase[part, j:j+1])
                    z = phase*order
                    cp.cos(z, out=z)
                    x[part] = z @ coeff[:-1, sl] + coeff[-1, sl]
                    del z, phase
                yield x, y
    arrays = [] if table is not None else [instrument.left, instrument.right]
    if comparison.centers is not None:
        arrays.append(comparison.centers.basis)
    for a in arrays:
        for sl in _tiles(a.shape[1], width):
            x, y = _panels(columns, sl.stop-sl.start)
            _fill(cp, x, a[:, sl])
            yield x, y


def _arrays(cp, a):
    for sl in blocks(a.shape[1], len(a)):
        yield upload(cp, a[:, sl])


def _others(cp, comparison, raw):
    """The same two full exposure frames, followed by the center basis."""
    instrument = comparison.prepared[1]
    table = instrument.table
    if table is None:
        yield from _arrays(cp, instrument.left)
        yield from _arrays(cp, instrument.right)
    else:
        for j, transform in enumerate(table.maps):
            d, n = len(transform)-1, comparison.n
            z = _buffer(raw, n, d)
            order = upload(cp, np.arange(1, d+1))
            phase = upload(cp, table.phase[:, j:j+1])
            cp.multiply(phase, order, out=z)
            cp.cos(z, out=z)
            for sl in blocks(transform.shape[1], n):
                coeff = upload(cp, transform[:, sl])
                panel = z @ coeff[:-1]
                panel += coeff[-1]
                yield panel
    if comparison.centers is not None:
        yield from _arrays(cp, comparison.centers.basis)


def _own(h, stride, columns, comparison, previous):
    """Consume one walk's columns, random vectors and exposure/center vectors."""
    cp, x = h.cp, columns.vectors
    mean = x.mean(axis=0)
    x -= mean
    m = Summary(len(x), stride, columns.values, mean.get(), (x.T @ x).get())
    first = previous is None
    table = comparison.prepared[1].table
    occupied = max(len(c)-1 for c in table.maps) if table is not None else 0
    narrow = len(columns.spare) < len(x) * max(occupied, comparison.probes)
    with _workspace(cp):
        schedule = _Stream if narrow else _Sample
        sample = schedule(h, comparison.probes, m, columns, first)
        if first:
            steps, trace = comparison._trace(m, sample, sample.products)
        else:
            steps, trace, moments = previous
            m.rest = comparison._rest(m, trace, sample.products)
        del sample
    pieces, history = [], []
    with _workspace(cp):
        if narrow:
            panels = _strips(cp, comparison, columns)
        else:
            raw = columns.spare[len(x)*occupied:]
            panels = ((v, raw[:v.size].reshape(v.shape) if raw.size >= v.size else None)
                      for v in _others(cp, comparison, columns.spare))
        for panel, work in panels:
            pieces.append((x.T @ panel).get())
            if first:
                history.append(ColumnPowers(h, h.stationary, panel, scratch=work).go(steps))
            del panel, work
    onto = np.column_stack(pieces) if pieces else np.empty((len(m.values), 0))
    if first:
        moments = np.column_stack(history) if history else np.empty((2*steps+1, 0))
    size = 2*len(comparison.prepared[1].inverse)
    m.onto, m.shadow = onto[:, :size], onto[:, size:].T
    comparison._stray(m, moments)
    return m, (steps, trace, moments)


def _across(h, comparison, m, other, product, x, steps):
    """Carry the other modes and their residuals after projecting out the centers."""
    cp, center = h.cp, comparison.centers
    values, residual = [], []
    with _workspace(cp):
        for sl in blocks(x.shape[1], len(x)):
            panel = x[:, sl] if isinstance(x, cp.ndarray) else upload(cp, x[:, sl])
            values.append(ColumnPowers(h, h.stationary, panel).go(steps))
            if center is not None:
                inside = panel.copy()
                for cols in blocks(center.basis.shape[1], len(x)):
                    inside -= upload(cp, center.basis[:, cols]) @ upload(cp, other.shadow[cols, sl])
                residual.append(ColumnPowers(h, h.stationary, inside).go(steps))
                del inside
    comparison._cross(m, other, product, np.column_stack(values),
                      np.column_stack(residual) if residual else None)


def _solve(h, count):
    if not h.connected:
        raise _Unavailable
    columns = _cuda_modes.leading(h, h.stationary, count)
    if columns is None:
        raise _Unavailable
    return columns


def _exchange(cp, columns, tail):
    """All-mode product, streaming only its uncontracted dimension."""
    product = np.empty((tail.shape[1], columns.vectors.shape[1]))
    for sl in _tiles(len(product), _width(columns)):
        x = _buffer(columns.spare, len(tail), sl.stop-sl.start)
        _fill(cp, x, tail[:, sl])
        product[sl] = (x.T @ columns.vectors).get()
    return product


def _pair(cp, comparison, count):
    observations, _, _, error = comparison.prepared
    previous = comparison.carried if comparison.carried is not None else (None, None)
    left = Nominations.of(cp, observations[0], error[0])
    if left is None:
        raise _Unavailable
    with left.expand(spatial=True) as h:
        columns = _solve(h, count)
        with _workspace(cp):
            a, first = _own(h, left.stride, columns, comparison, previous[0])
    right = Nominations.of(cp, observations[1], error[1])
    if right is None:
        raise _Unavailable
    stride = right.stride
    if len(columns.spare) < columns.vectors.size:
        # A compact restart does not leave room for the opposite modes.
        # Swap them through one complete host slot instead. Release the
        # archive of a view as soon as its operator is built.
        tail = columns.vectors.get()
        del columns
        with right.expand(spatial=True) as h:
            del right
            columns = _solve(h, count)
            with _workspace(cp):
                b, second = _own(h, stride, columns, comparison, previous[1])
                product = _exchange(cp, columns, tail)
            _across(h, comparison, b, a, product.T, tail, second[0])
            if tail.shape == columns.vectors.shape:
                columns.vectors.get(out=tail)
            else:
                del tail
                tail = columns.vectors.get()
            del columns
        with left.expand(spatial=True) as h:
            _across(h, comparison, a, b, product, tail, first[0])
        return [a, b], product, [first, second]

    with right.expand(spatial=True) as h:
        # This view need not be reconstructed. Reuse the host space
        # occupied by its archive to hold the first view's vectors.
        del right
        n, width = columns.vectors.shape
        # Balance the exchanged rows, including the trace panel that
        # shares their lifetime. The first solve supplies its size; the
        # split changes no product even if the second spectrum is wider.
        extra = _scratch(columns, comparison.probes) if previous[1] is None else 0
        middle = max(0, (n*width - extra) // (2*width))
        with _workspace(cp):
            # The two halves have the same row pitch. Reassemble them
            # directly in the spare space of the next solve before any
            # product, so no dot or norm ever sees a divided column.
            head = columns.vectors[:middle].copy()
            tail = columns.vectors[middle:].get()
            del columns
            columns = _solve(h, count)
            with _workspace(cp):
                b, second = _own(h, stride, columns, comparison, previous[1])
            source = _buffer(columns.spare, n, width)
            source[:middle] = head
            _fill(cp, source[middle:], tail)
            del head, tail
        with _workspace(cp):
            product = (source.T @ columns.vectors).get()
        _across(h, comparison, b, a, product.T, source, second[0])
    del source
    with left.expand(spatial=True) as h:
        _across(h, comparison, a, b, product, columns.vectors, first[0])
    return [a, b], product, [first, second]


def paired(cp, comparison, count):
    """Summaries and cache or None to use the ordinary complete solve."""
    try:
        return _pair(cp, comparison, count)
    except (_Unavailable, cp.cuda.memory.OutOfMemoryError):
        return None
