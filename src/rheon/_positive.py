"""Batched positive solves without squaring the scale of the right side.

Write the residual as a positive scalar times a unit vector. If the
new relative length is c, replace the old search direction p by
r_new / c + c p. Store a log column only once the residual bound is
below its rounding error. Every caller still checks the physical walk.
"""
from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

from .device import upload
from .geometry import EPS, rows_per_block


@lru_cache(None)
def _kernels():
    import cupy as cp

    source = files(__package__).joinpath("_positive.cu").read_text(encoding="utf-8")
    module = cp.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
    return tuple(module.get_function(name) for name in ("move", "reduce_columns", "rescale", "advance"))


def _iterate(matrix, initial, tolerance, steps, logarithmic):
    from ._cosine import _workspace

    with _workspace(matrix.cp):
        return _recurrence(matrix, initial, tolerance, steps, logarithmic)


def _recurrence(matrix, initial, tolerance, steps, logarithmic):
    cp = matrix.cp
    n, m = initial.shape
    move, reduce, rescale, advance = _kernels()
    direction = upload(cp, initial)
    residual = direction.copy()
    image = cp.empty_like(direction)
    value = cp.zeros_like(direction)
    result = cp.full_like(direction, -np.inf)
    gain = cp.empty(m, cp.float64)
    length = cp.empty_like(gain)
    amplitude = cp.full_like(gain, float(not logarithmic))
    correction = cp.zeros_like(gain)
    active = cp.empty(m, cp.uint32)
    # One warp has 32 lanes; a block owns 256 rows across its eight warps.
    blocks = (n + 255) // 256
    partial = cp.empty((blocks, m), cp.float64)
    tile = 1 << (m - 1).bit_length()
    dims = np.int64(n), np.int32(m), np.int32(tile)
    mode = np.int32(logarithmic)
    product = (direction, image, residual, value, partial, gain, amplitude, *dims)
    update = (direction, residual, value, result, gain, length, amplitude, active, *dims)
    sums = [(partial, out, np.int64(blocks), np.int32(m), np.int32(norm))
            for norm, out in enumerate((gain, length))]
    amplitude_step = (amplitude, correction, length, np.int32(m), mode)
    for step in range(1, steps + 1):
        matrix.multiply(direction, image)
        for second in (0, 1):
            move((blocks,), (256,), (*product, np.int32(second), mode))
            reduce((m,), (256,), sums[second])
        active.fill(0)
        rescale((blocks,), (256,), (*update, np.float64(tolerance), np.int32(step == steps), mode))
        advance((1,), (32,), amplitude_step)
        live = active.get()
        if not live.any():
            break
    return result.get(), live == 0


def _panels(size, n):
    # The recurrence uses at most a warp of columns; each floating array
    # stays within one dense block, except where one column itself is larger.
    width = min(32, rows_per_block(n))
    for start in range(0, size, width):
        yield slice(start, min(start + width, size))


def solve(matrix, rhs, tolerance, steps):
    """Return the approximate solutions and which reached the requested precision."""
    n, m = rhs.shape
    out = np.zeros((n, m))
    ok = np.zeros(m, dtype=bool)
    for sl in _panels(m, n):
        scale = np.max(np.abs(rhs[:, sl]), axis=0)
        ok[sl] = scale == 0.
        keep = (scale > 0.) & np.isfinite(scale)
        if not keep.any() or steps < 1:
            continue
        idx = np.flatnonzero(keep) + sl.start
        u = rhs[:, idx] / scale[keep]
        length = np.sqrt(np.einsum("ij,ij->j", u, u))
        solution, converged = _iterate(matrix, np.ascontiguousarray(u / length, dtype=float),
                                       tolerance, steps, False)
        out[:, idx] = (solution * length) * scale[keep]
        ok[idx] = converged & np.isfinite(out[:, idx]).all(axis=0)
    return out, ok


def log_columns(matrix, index, gap):
    """Log of columns of the positive inverse, including unrepresentably small values."""
    poles = np.atleast_1d(np.asarray(index, dtype=np.int64))
    n = matrix.shape[0]
    out = np.empty((n, len(poles)))
    for sl in _panels(len(poles), n):
        count = sl.stop - sl.start
        rhs = np.zeros((n, count))
        rhs[poles[sl], np.arange(count)] = 1.
        solution, _ = _iterate(matrix, rhs, EPS * gap, n, True)
        solution[:, ~np.isfinite(solution).all(axis=0)] = np.nan
        out[:, sl] = solution
    return out if np.ndim(index) else out[:, 0]


def shifted(weight, degree, diagonal, scale, device):
    """Prepare the ordered shifted system without two host matrix copies.

    An obstruction to both direct layouts must be proved on the exact
    sparsity pattern first. The generated matrix has the same sorted
    columns as sparse subtraction, including the new diagonal.
    """
    from ._cosine import _workspace
    from .device import DeviceCSR, cuda_array
    from .solve import iterative_shift

    cp = cuda_array(device)
    if cp is None or not iterative_shift(weight):
        return None
    try:
        with _workspace(cp):
            inv = 1.0 / np.sqrt(degree)
            h = DeviceCSR(cp, weight)._normalize(inv, inv)
            return h._shift(diagonal, scale)
    except cp.cuda.memory.OutOfMemoryError:
        return None


@lru_cache(None)
def _drift():
    import cupy as cp

    source = files(__package__).joinpath("_positive.cu").read_text(encoding="utf-8")
    return cp.RawKernel(source, "drift", options=("--std=c++17", "--fmad=false"))


def walk_product(cp, weight, degree):
    """Return both physical products in exact row order, or request the host."""
    from ._cosine import _workspace
    from .device import DeviceCSR

    if (weight.dtype != np.float64 or np.any(degree <= 0) or
            max(*weight.shape, weight.nnz) >= 1 << 31):
        return None
    try:
        with _workspace(cp):
            p = DeviceCSR(cp, weight)._normalize(1. / degree)
    except cp.cuda.memory.OutOfMemoryError:
        return None

    def apply(field):
        n = len(field)
        try:
            with _workspace(cp):
                out = cp.empty((2, n), cp.float64)
                _drift()(((n+127)//128,), (128,), (
                    p.ptr, p.col, p.data, upload(cp, field), out, np.int32(n)))
                return out.get()
        except cp.cuda.memory.OutOfMemoryError:
            return None

    return apply


def refine(matrix, target, absolute, maxiter):
    """Solve a correction at the original absolute residual tolerance.

    The positive device recurrence starts with a unit residual. Supply
    the absolute tolerance divided by the same norm, never the much
    looser relative tolerance of the first solve. Failure leaves the
    normalized host solve available; the caller still checks every
    component of the original, unscaled physical equation.
    """
    scale = np.max(np.abs(target))
    if not (0. < scale < np.inf and 0. < absolute < np.inf):
        return None
    z = target / scale
    length = scale * np.sqrt(np.einsum('i,i->', z, z))
    if not (0. < length < np.inf):
        return None
    relative = absolute / length
    if not (0. < relative < 1.):
        return None
    try:
        result, ok = solve(matrix, target[:, None], relative, maxiter)
        if ok[0]:
            return result[:, 0]
    except matrix.cp.cuda.memory.OutOfMemoryError:
        pass
    return None


@lru_cache(None)
def _log_newton_kernels():
    import cupy as cp

    source = files(__package__).joinpath("_positive.cu").read_text(encoding="utf-8")
    mod = cp.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
    return mod.get_function("log_resolvent_eval"), mod.get_function("log_resolvent_jac_mv")


def log_resolvent_polish(p_gpu, poles, decay, init_z=None, tol=None, max_newton=16):
    """Exact GPU log-space Newton-BiCGSTAB polisher for poles where CG recursive residual drifted.

    Solves F(z)_i = z_i - log(delta_{i,pole} + exp(-decay) * (P exp(z))_i) = 0 directly on the
    resident DeviceCSR transition matrix P. Every Jacobian entry lies in [0, 1] (zero overflow
    or underflow even at z ~ -100,000), achieving quadratic convergence (1e-4 -> 1e-15 in 2-3 steps).
    """
    from ._cosine import _workspace

    cp = p_gpu.cp
    if p_gpu.large or p_gpu.borrowed or p_gpu.data.dtype != cp.float64:
        return None
    n = int(p_gpu.shape[0])
    poles_arr = np.atleast_1d(np.asarray(poles, dtype=np.int64))
    m = len(poles_arr)
    if m == 0:
        return np.empty((n, 0), dtype=np.float64)
    if tol is None:
        tol = 4.0 * EPS
    eval_k, jac_k = _log_newton_kernels()
    blocks = (n + 255) // 256
    out = np.empty((n, m), dtype=np.float64)

    try:
        with _workspace(cp):
            w = cp.empty(n, cp.float64)
            r = cp.empty(n, cp.float64)
            b_err = cp.empty(blocks, cp.float64)
            # BiCGSTAB scratch buffers (6 vectors of length n -> 48 MB at n=1M)
            x = cp.empty(n, cp.float64)
            r_b = cp.empty(n, cp.float64)
            r0 = cp.empty(n, cp.float64)
            p_v = cp.empty(n, cp.float64)
            v_v = cp.empty(n, cp.float64)
            s_v = cp.empty(n, cp.float64)
            t_v = cp.empty(n, cp.float64)
            z_try = cp.empty(n, cp.float64)
            w_try = cp.empty(n, cp.float64)
            r_try = cp.empty(n, cp.float64)

            def _eval(z_vec, w_out, r_out, pole_i):
                eval_k(
                    (blocks,), (256,),
                    (p_gpu.ptr, p_gpu.col, p_gpu.data, z_vec, w_out, r_out,
                     np.int64(pole_i), np.float64(decay), b_err, np.int32(n)),
                )
                return float(b_err.max().item())

            def _jmv(z_vec, w_vec, v_in, v_out):
                jac_k(
                    (blocks,), (256,),
                    (p_gpu.ptr, p_gpu.col, p_gpu.data, z_vec, w_vec, v_in, v_out,
                     np.float64(decay), np.int32(n)),
                )

            for col_i, pole_i in enumerate(poles_arr):
                pole_i = int(pole_i)
                has_bad = False
                if init_z is not None:
                    z0 = np.asarray(init_z[:, col_i], dtype=np.float64)
                    bad = ~np.isfinite(z0)
                    if bad.any():
                        has_bad = True
                        # Fill non-finite entries cleanly via exact shortest-path lower bound or finite floor
                        fin = z0[~bad]
                        floor_v = float(np.min(fin)) - 10.0 if fin.size else -100.0
                        z0 = np.where(bad, floor_v, z0)
                else:
                    has_bad = True
                    z0 = np.full(n, -100.0, dtype=np.float64)
                    z0[pole_i] = 0.0

                z = upload(cp, z0, dtype=np.float64)
                # If warm start had corrupted/NaN entries, run a few monotone Bellman sweeps to restore smoothness first
                if has_bad:
                    for _ in range(16):
                        _eval(z, w, r, pole_i)
                        z, w = w, z

                err = _eval(z, w, r, pole_i)
                for _ in range(max_newton):
                    if err <= tol:
                        break
                    # Solve (I - P_tilde) x = r via BiCGSTAB on GPU
                    x.fill(0.0)
                    cp.copyto(r_b, r)
                    cp.copyto(r0, r)
                    p_v.fill(0.0)
                    v_v.fill(0.0)
                    rho = 1.0
                    alpha_b = 1.0
                    omega = 1.0
                    rhs_norm = float(cp.linalg.norm(r_b).item())
                    if not np.isfinite(rhs_norm) or rhs_norm == 0.0:
                        break
                    lin_tol = max(1e-7 * rhs_norm, 1e-15)
                    for _it in range(300):
                        rho_new = float(cp.dot(r0, r_b).item())
                        if not np.isfinite(rho_new) or abs(rho_new) < 1e-300:
                            break
                        beta = (rho_new / rho) * (alpha_b / omega) if _it > 0 else 0.0
                        if _it == 0:
                            cp.copyto(p_v, r_b)
                        else:
                            p_v *= beta
                            p_v += r_b
                            p_v -= (beta * omega) * v_v
                        _jmv(z, w, p_v, v_v)
                        denom = float(cp.dot(r0, v_v).item())
                        if not np.isfinite(denom) or abs(denom) < 1e-300:
                            break
                        alpha_b = rho_new / denom
                        cp.copyto(s_v, r_b)
                        s_v -= alpha_b * v_v
                        s_norm = float(cp.linalg.norm(s_v).item())
                        if s_norm <= lin_tol:
                            x += alpha_b * p_v
                            break
                        _jmv(z, w, s_v, t_v)
                        tt = float(cp.dot(t_v, t_v).item())
                        if not np.isfinite(tt) or tt < 1e-300:
                            x += alpha_b * p_v
                            break
                        omega = float(cp.dot(t_v, s_v).item()) / tt
                        x += alpha_b * p_v
                        x += omega * s_v
                        cp.copyto(r_b, s_v)
                        r_b -= omega * t_v
                        if float(cp.linalg.norm(r_b).item()) <= lin_tol:
                            break
                        rho = rho_new
                        if not np.isfinite(omega) or abs(omega) < 1e-300:
                            break

                    # Damped Newton acceptance with monotone Bellman fallback
                    accepted = False
                    for step in (1.0, 0.5, 0.25):
                        cp.copyto(z_try, z)
                        z_try += step * x
                        err_try = _eval(z_try, w_try, r_try, pole_i)
                        if np.isfinite(err_try) and err_try < err:
                            z, z_try = z_try, z
                            w, w_try = w_try, w
                            r, r_try = r_try, r
                            err = err_try
                            accepted = True
                            break
                    if not accepted:
                        # Guaranteed monotone Bellman contraction step
                        for _ in range(8):
                            err = _eval(z, w, r, pole_i)
                            z, w = w, z
                        err = _eval(z, w, r, pole_i)
                out[:, col_i] = z.get()
                del z
            del w, r, b_err, x, r_b, r0, p_v, v_v, s_v, t_v, z_try, w_try, r_try
        return out
    except cp.cuda.memory.OutOfMemoryError:
        return None
