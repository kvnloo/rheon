"""Finite-mass local transfer, including exact ties and component interfaces."""
from __future__ import annotations

import operator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .device import cores, cuda_array
from .geometry import BLOCK_BYTES, EPS, blocks, squared_norm


def tract_size(n: int) -> int:
    """Balance the number of tracts n/k with the sample mass k per tract."""
    return min(n - 1, int(np.ceil(np.sqrt(n))))



def mesh(n: int) -> int:
    """Neighbors of every cell in the graphs that walkers move on. About log2 n of them keep all cells in one piece; with four times as many, walks do not
    depend on the number any more. Never more than a tract."""
    return min(tract_size(n), 4 * int(np.ceil(np.log2(n))))


def lifetime(n: int) -> float:
    """A diffusing particle survives a tract of k steps with probability 1/k."""
    k = tract_size(n)
    if k <= 1:
        raise ValueError("At least three observations are required")
    return float(k / np.log(k))

def _dense_search(x, query, count, leave_out):
    """Matrix products on all cores find the neighbors; their distances are then taken directly, since a product loses those of near matches."""
    from sklearn.neighbors import NearestNeighbors

    n = len(query)
    if not x.shape[1]:
        x, query = np.zeros((len(x), 1)), np.zeros((n, 1))
    search = NearestNeighbors(n_neighbors=count + int(leave_out), algorithm="brute", metric="sqeuclidean").fit(x)
    idx = search.kneighbors(query, return_distance=False).astype(np.int32)
    if leave_out:
        # Among more exact copies than neighbors the row itself may be missing.
        own = idx == np.arange(n)[:, None]
        own[~own.any(axis=1), -1] = True
        idx = idx[~own].reshape(n, count)
    idx.sort(axis=1)
    d2 = np.empty(idx.shape)
    threads = cores()

    def measure(sl):
        near = x[idx[sl]]
        near -= query[sl, None]
        d = np.einsum("ijk,ijk->ij", near, near)
        rank = np.argsort(d, axis=1, kind="stable")
        idx[sl], d2[sl] = np.take_along_axis(idx[sl], rank, axis=1), np.take_along_axis(d, rank, axis=1)
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(measure, blocks(n, threads * count * x.shape[1])))
    return idx, d2


def _tree_search(x, query, count, leave_out):
    tree = x if isinstance(x, cKDTree) else cKDTree(x)
    distance, index = tree.query(query, k=count + int(leave_out), workers=cores())
    distance = distance.reshape(len(query), -1)
    index = index.reshape(len(query), -1)
    if leave_out:
        keep = index != np.arange(len(query))[:, None]
        keep[:, -1] &= keep.sum(axis=1) <= count
        distance = distance[keep].reshape(len(query), count)
        index = index[keep].reshape(len(query), count)
    return index.astype(np.int32), distance**2



_SHORTLIST_SQDIST_KERNEL = None


def _exact_sqdist_shortlist(ref, q64, top_cand):
    """Exact FP64 direct squared Euclidean distances for shortlisted (m, K) candidates without 3D VRAM allocation."""
    import torch

    m_sl, k_cand = top_cand.shape
    d = ref.shape[1]
    if torch.version.cuda and d <= 128 and m_sl * k_cand >= 16384:
        try:
            import triton
            import triton.language as tl

            global _SHORTLIST_SQDIST_KERNEL
            if _SHORTLIST_SQDIST_KERNEL is None:
                @triton.jit
                def _sqdist_kernel(
                    q_ptr, ref_ptr, idx_ptr, out_ptr,
                    M, K, D,
                    sq_m, sq_d, sr_n, sr_d, si_m, si_k, so_m, so_k,
                    BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr,
                ):
                    row = tl.program_id(0)
                    blk = tl.program_id(1)
                    offs_k = blk * BLOCK_K + tl.arange(0, BLOCK_K)
                    mask_k = offs_k < K
                    offs_d = tl.arange(0, BLOCK_D)
                    mask_d = offs_d < D
                    q_row = tl.load(q_ptr + row * sq_m + offs_d * sq_d, mask=mask_d, other=0.0).to(tl.float64)
                    c_idx = tl.load(idx_ptr + row * si_m + offs_k * si_k, mask=mask_k, other=0).to(tl.int64)
                    r_blk = tl.load(
                        ref_ptr + c_idx[:, None] * sr_n + offs_d[None, :] * sr_d,
                        mask=mask_k[:, None] & mask_d[None, :],
                        other=0.0,
                    ).to(tl.float64)
                    diff = r_blk - q_row[None, :]
                    acc = tl.sum(diff * diff, axis=1)
                    tl.store(out_ptr + row * so_m + offs_k * so_k, acc, mask=mask_k)

                _SHORTLIST_SQDIST_KERNEL = _sqdist_kernel

            block_d = 1 << max(4, (d - 1).bit_length())
            block_k = 32 if block_d >= 64 else 64
            out = torch.empty((m_sl, k_cand), dtype=torch.float64, device=ref.device)
            grid = (m_sl, (k_cand + block_k - 1) // block_k)
            _SHORTLIST_SQDIST_KERNEL[grid](
                q64, ref, top_cand, out,
                m_sl, k_cand, d,
                q64.stride(0), q64.stride(1),
                ref.stride(0), ref.stride(1),
                top_cand.stride(0), top_cand.stride(1),
                out.stride(0), out.stride(1),
                BLOCK_K=block_k, BLOCK_D=block_d,
            )
            return out
        except (ImportError, RuntimeError, ValueError, TypeError) as _triton_err:
            if isinstance(_triton_err, MemoryError) or "out of memory" in str(_triton_err).lower():
                raise

    sub_step = max(1, (128 * 1024 * 1024) // max(1, k_cand * d * 8))
    sq_cand = torch.empty((m_sl, k_cand), dtype=torch.float64, device=ref.device)
    for s0 in range(0, m_sl, sub_step):
        s1 = min(m_sl, s0 + sub_step)
        diff = ref[top_cand[s0:s1]] - q64[s0:s1, None, :]
        diff.square_()
        sq_cand[s0:s1] = diff.sum(dim=2)
        del diff
    return sq_cand


def _cuda_search(x, query, count, leave_out, *, indices_only=False):
    import math
    import torch

    # Use certified boxed Triton self-search when all-pair distances exceed one work block (bails out if high-D boxes don't prune).
    if query is x and len(x) ** 2 * 8 > BLOCK_BYTES and torch.version.cuda:
        try:
            import triton
        except ImportError:
            pass
        else:
            if int(triton.__version__.split(".")[0]) >= 3:
                from .frontier import search

                result = search(x, count, leave_out)
                if result is not None:
                    return result

    # Certified IEEE-754 FP32-screened -> FP64-exact CUDA search:
    # Uses fast FP32 cuBLAS GEMM (30+ TFLOPS on consumer/L4 GPUs vs 0.47 TFLOPS FP64) with a rigorous
    # worst-case rounding interval to shortlist candidates, verifies every row's separation certificate
    # (falling back to exact FP64 GEMM on any uncertain row), and computes direct FP64 squared differences
    # on the shortlisted candidates. Zero approximation; exact FP64 distances returned.
    device = torch.device("cuda")
    n_ref, d = x.shape
    n_q = len(query)
    idx = np.empty((n_q, count), np.int32)
    d2 = np.empty((n_q, count), dtype=np.float64)

    # Check if power-of-two scaling fits safely inside float32 normal range
    max_abs = float(max(np.max(np.abs(x), initial=0.0), 0.0 if query is x else np.max(np.abs(query), initial=0.0)))
    use_f32_screen = False
    if d > 0 and max_abs > 0.0 and np.isfinite(max_abs):
        exp_sc = int(np.frexp(max_abs)[1])
        f32 = np.finfo(np.float32)
        g32 = (d + 4) * float(f32.eps)
        if 2.0 * g32 < 0.25 and abs(exp_sc) < 900:
            use_f32_screen = True

    with torch.no_grad():
        ref = torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64, device=device)
        norm64 = (ref * ref).sum(dim=1)
        if use_f32_screen:
            ref_sc = torch.as_tensor(np.ascontiguousarray(np.ldexp(x, -exp_sc)), dtype=torch.float32, device=device)
            ref_sc_T = ref_sc.T.contiguous()
            norm32 = (ref_sc * ref_sc).sum(dim=1)
            # Worst-case additive bound on float32 squared distance (scaled coordinates bounded by 1):
            # Each cast introduces <= eps32/2; GEMM of length d introduces <= g32*(||q||^2 + ||x||^2);
            # total squared distance error <= err_coeff * (||q||^2 + ||x||^2) + err_abs
            err_coeff = float(4.0 * g32 / (1.0 - g32))
            err_abs = float(8.0 * d * float(f32.eps))
            avail = n_ref - int(leave_out)
            keep_base = min(avail, count + max(16, math.isqrt(count) + 1))

        # Tile size: float32 costs matrix is half the bytes of float64 (8 bytes/item for safety)
        for sl in blocks(n_q, n_ref, item_bytes=8 if use_f32_screen else 16):
            q64 = ref[sl] if leave_out else torch.as_tensor(np.ascontiguousarray(query[sl]), dtype=torch.float64, device=device)
            m_sl = q64.shape[0]
            if use_f32_screen and keep_base < avail:
                q32 = ref_sc[sl] if leave_out else torch.as_tensor(np.ascontiguousarray(np.ldexp(query[sl], -exp_sc)), dtype=torch.float32, device=device)
                qn32 = (q32 * q32).sum(dim=1)
                costs32 = torch.addmm(norm32[None, :], q32, ref_sc_T, alpha=-2.0)
                costs32.add_(qn32[:, None])
                if leave_out:
                    costs32[:, sl].diagonal().fill_(torch.inf)
                span = min(keep_base + 1, n_ref)
                vals, pos = torch.topk(costs32, span, largest=False, dim=1)
                # Conservative per-row upper bound on k-th distance vs lower bound on (keep_base)-th omitted distance
                max_ref_norm = float(norm32.max().item())
                row_err = err_coeff * (qn32 + max_ref_norm) + err_abs
                uncertain = (vals[:, keep_base] - row_err) <= (vals[:, count - 1] + row_err)
                if indices_only:
                    unc_set = (vals[:, count] - row_err) <= (vals[:, count - 1] + row_err)
                    if float(unc_set.float().mean().item()) < 0.05:
                        idx_sl = pos[:, :count].to(torch.int32)
                        del costs32, vals, pos
                        unc_rows = torch.nonzero(unc_set, as_tuple=False).view(-1)
                        if len(unc_rows):
                            q_u = q64[unc_rows]
                            costs64 = torch.addmm(norm64[None, :], q_u, ref.T, alpha=-2.0)
                            if leave_out:
                                orig_u = sl.start + unc_rows
                                costs64[torch.arange(len(unc_rows), device=device), orig_u] = torch.inf
                            idx_sl[unc_rows] = torch.topk(costs64, count, largest=False, dim=1).indices.to(torch.int32)
                            del costs64
                        idx[sl] = idx_sl.cpu().numpy()
                        continue
                top_cand = pos[:, :keep_base]
                del costs32, vals, pos

                # Direct exact FP64 squared differences on shortlisted candidates (zero-alloc Triton kernel when available)
                sq_cand = _exact_sqdist_shortlist(ref, q64, top_cand)
                sq_best, ord_b = torch.topk(sq_cand, count, largest=False, dim=1)
                sq_sorted, ord_s = torch.sort(sq_best, dim=1)
                idx_sl = torch.gather(torch.gather(top_cand, 1, ord_b), 1, ord_s)
                d2_sl = sq_sorted
                del top_cand, sq_cand, sq_best, ord_b, ord_s

                # Exact FP64 fallback for any uncertified rows
                unc_rows = torch.nonzero(uncertain, as_tuple=False).view(-1)
                if len(unc_rows):
                    q_u = q64[unc_rows]
                    costs64 = torch.addmm(norm64[None, :], q_u, ref.T, alpha=-2.0)
                    if leave_out:
                        orig_u = sl.start + unc_rows
                        costs64[torch.arange(len(unc_rows), device=device), orig_u] = torch.inf
                    top_u = torch.topk(costs64, count, largest=False, dim=1).indices
                    del costs64
                    diff_u = ref[top_u] - q_u[:, None, :]
                    sq_u = (diff_u * diff_u).sum(dim=2)
                    sq_us, ord_u = torch.sort(sq_u, dim=1)
                    idx_sl[unc_rows] = torch.gather(top_u, 1, ord_u)
                    d2_sl[unc_rows] = sq_us
                idx[sl] = idx_sl.cpu().numpy()
                d2[sl] = d2_sl.cpu().numpy()
            else:
                costs = torch.addmm(norm64[None, :], q64, ref.T, alpha=-2.0)
                if leave_out:
                    costs[:, sl].diagonal().fill_(torch.inf)
                top_idx = torch.topk(costs, count, largest=False, dim=1).indices
                del costs
                sub_step = max(1, (32 * 1024 * 1024) // max(1, count * d * 8))
                sq_all = torch.empty((m_sl, count), dtype=torch.float64, device=device)
                for s0 in range(0, m_sl, sub_step):
                    s1 = min(m_sl, s0 + sub_step)
                    diff = ref[top_idx[s0:s1]] - q64[s0:s1, None, :]
                    sq_all[s0:s1] = (diff * diff).sum(dim=2)
                sq_sorted, order = torch.sort(sq_all, dim=1)
                idx[sl] = torch.gather(top_idx, 1, order).cpu().numpy()
                d2[sl] = sq_sorted.cpu().numpy()
    return idx, d2


def _in_few_dimensions(x):
    """The tree has exact pruning; dense blocks are cheaper in many dimensions."""
    return 0 < x.shape[1] and 2 ** min(x.shape[1], len(x).bit_length()) < len(x)


def _within_reach(x, rank):
    """The share of all cells that a tree could not exclude from the neighbors of a cell up to this rank.

    Every level of the tree cuts the cells along one more axis, down to pieces of 16. So it can exclude no cell within that distance along the first axes.
    """
    n = len(x)
    rows = x[np.linspace(0, n - 1, min(n, 64)).astype(np.int64)]
    far = _dense_search(x, rows, rank + 1, False)[1][:, -1]
    axes = np.argsort(-x.var(axis=0), kind="stable")[:max(1, n.bit_length() - 4)]
    rows, found = rows[:, axes], 0
    for sl in blocks(n, len(rows)):
        found += np.count_nonzero(cdist(rows, x[sl][:, axes], "sqeuclidean") <= far[:, None])
    return found / (n * len(rows))


def nearest(x, k, query=None, *, device="cpu", indices_only=False, radius_at=None):
    """Return k neighbors and squared distances in increasing order.

    With no query leave self out. A positive one-based ``radius_at`` asks
    for a third array: the squared distance at that rank for each query.
    """
    leave_out = query is None
    if leave_out:
        query = x
    k = operator.index(k)
    available = len(x) - int(leave_out)
    if not 0 < k <= available:
        raise ValueError("Invalid neighborhood size")
    rank = k if radius_at is None else operator.index(radius_at)
    if not 0 < rank <= available:
        raise ValueError("Invalid radius rank")
    search_device = device
    if device == "cuda":
        from ._contacts import accelerated

        result = accelerated(x, query, k, rank, leave_out)
        if result is not None:
            return result[:2] if radius_at is None else result
        try:
            import torch

            has_torch_cuda = bool(torch.cuda.is_available())
        except ImportError:
            has_torch_cuda = False
        if not has_torch_cuda:
            search_device = "cpu"
    if radius_at is not None:
        if not leave_out or rank < k:
            need = max(k, rank)
            i, d = nearest(x, need, None if leave_out else query, device=search_device)
            return i[:, :k].copy(), d[:, :k].copy(), d[:, rank - 1].copy()
        n = len(x)
        idx, d2, far = np.empty((n, k), np.int32), np.empty((n, k)), np.empty(n)
        # The neighbors are the same. To visit a cell in a tree takes about as long as 16 of them in a product of matrices.
        tree = cKDTree(x) if search_device != "cuda" and (_in_few_dimensions(x) or x.shape[1] and 16 * _within_reach(x, rank) < 1) else None
        for sl in blocks(n, 2 * rank):
            i, d = nearest(x, rank + 1, x[sl], device=search_device) if tree is None else _tree_search(tree, x[sl], rank + 1, False)
            # Drop the row itself. Among more exact copies than neighbors it may be missing: then any of them.
            own = i == np.arange(sl.start, sl.start + len(i))[:, None]
            own[~own.any(axis=1), 0] = True
            i, d = i[~own].reshape(-1, rank), d[~own].reshape(-1, rank)
            idx[sl], d2[sl], far[sl] = i[:, :k], d[:, :k], d[:, -1]
        return idx, d2, far
    if search_device == "cuda":
        return _cuda_search(x, query, k, leave_out, indices_only=indices_only)
    if _in_few_dimensions(x):
        return _tree_search(x, query, k, leave_out)
    return _dense_search(x, query, k, leave_out)


def _kernel(d2, a, b):
    # Independent Gaussian localizations add their variances. The common
    # scale limit is exp(-distance² / radius²). The exponent of a directed
    # neighbor is never below -2, including an isolated point near an atom.
    scale = (a*a + b*b) / 2
    cost = np.divide(d2, scale, out=np.full_like(d2, np.inf), where=scale > 0)
    cost[d2 == 0] = 0.0
    return np.exp(-cost)


@dataclass
class Neighborhood:
    index: np.ndarray
    squared: np.ndarray
    radius: np.ndarray
    directed: sparse.csr_matrix
    tied: np.ndarray
    tie_mass: sparse.csr_matrix | None
    stride: float = 1.0

    def average(self, field):
        """Average over a tract: over the neighbors, as many times as steps between them lead to its edge."""
        whole = int(self.stride)
        for _ in range(whole):
            field = self._mean(field)
        part = self.stride - whole
        return (1 - part) * field + part * self._mean(field) if part else field

    def _mean(self, field):
        """Integrate over the neighbors including every tied one."""
        n, k = self.index.shape
        field, threads = np.asarray(field), cores()
        out = np.empty(field.shape, dtype=float)

        def part(sl):
            np.mean(np.take(field, self.index[sl], axis=0), axis=1, out=out[sl])

        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(part, blocks(n, threads * k * (field.size // n))))
        if len(self.tied):
            out[self.tied] = self.tie_mass @ field
        return out


@dataclass
class Contacts:
    """The nearest others of every cell, the closest first: those on the mesh and one more. `far` holds the squared distance to the edge of a tract, if a
    tract reaches farther."""

    index: np.ndarray | None
    squared: np.ndarray | None
    far: np.ndarray | None
    packed: object | None = None

    @property
    def width(self):
        return self.packed.width if self.packed is not None else self.index.shape[1]

    def prefix(self, x, count):
        if self.packed is not None:
            return self.packed.prefix(x, count)
        return self.index[:, :count], self.squared[:, :count]

    @classmethod
    def shared(cls, x, *, device):
        """Store only neighbor IDs between uses, when the search supports it."""
        cp = cuda_array(device)
        if cp is not None:
            from ._mesh import Packed

            table = Packed.of(cp, x)
            if table is not None:
                return cls(None, None, table.far, table)
        return cls.of(x, device=device)

    @classmethod
    def of(cls, x, *, device="cpu"):
        n = len(x)
        k, tract = mesh(n), tract_size(n)
        count = min(k + 1, n - 1)
        return cls(*(nearest(x, count, device=device, radius_at=tract) if k < tract else (*nearest(x, count, device=device), None)))


def neighborhood(x, k=None, *, device="cpu", mapped_error=0.0, near=None) -> Neighborhood:
    """A fractional last shell gives exactly k observations before weighting.

    Without k these are the neighbors on the mesh. Then `stride` is the number of steps between them that lead as far as one step to the cells of a whole
    tract: a walk covers ground with the square of its steps. `near` holds the contacts of these cells if they have been found already.
    """
    n, d = x.shape
    far, count = None, min((mesh(n) if k is None else k) + 1, n - 1)
    if k is None and near is None:
        near = Contacts.of(x, device=device)
    if near is not None and near.width >= count:
        idx, d2 = near.prefix(x, count)
        far = near.far if k is None else None
    else:
        idx, d2 = nearest(x, count, device=device)
    k = mesh(n) if k is None else k
    # Projection can map distinct observations to the same point. Before
    # normalizing by a local radius, collapse distances below the combined
    # error of the two coordinates (each a length-max(n,d) reduction).
    err = max(n, d) * EPS * np.sqrt(np.max(squared_norm(x))) + mapped_error
    zero = (2 * err) ** 2
    d2[d2 <= zero] = 0.0
    radius, stride = np.sqrt(d2[:, k - 1]), 1.0
    if far is not None and np.any(radius):
        near = radius > 0
        stride = float(np.exp(np.mean(np.log(far[near] / d2[near, k - 1]))))
    # A squared distance is at most 4 times the largest squared radius.
    # Compare *two* of them, allowing for subtraction, squaring and the
    # dimension-d reduction in the usual floating point gamma bound.
    gamma = (d + 2) * EPS / (1 - (d + 2) * EPS)
    tol = 2 * 4 * np.max(squared_norm(x)) * gamma
    ambiguous = (np.flatnonzero(d2[:, k] - d2[:, k - 1] <= tol)
                 if k < count else np.empty(0, dtype=np.int64))
    idx, d2 = np.ascontiguousarray(idx[:, :k]), np.ascontiguousarray(d2[:, :k])
    wt = np.empty((n, k), dtype=np.float64)
    idx_csr = None
    pre_sorted = False
    if device == "cuda" and n * k > 1_000_000 and cuda_array(device) is None:
        import torch
        sort_on_gpu = len(ambiguous) == 0 and n < (1 << 31)
        if sort_on_gpu:
            idx_csr = np.empty((n, k), dtype=np.int32)
        with torch.no_grad():
            r2_g = torch.as_tensor(radius * radius, dtype=torch.float64, device="cuda")
            for sl in blocks(n, k, item_bytes=32):
                d2_g = torch.as_tensor(d2[sl], dtype=torch.float64, device="cuda")
                ix_g = torch.as_tensor(idx[sl], dtype=torch.long, device="cuda")
                sc_g = 0.5 * (r2_g[sl, None] + r2_g[ix_g])
                cost_g = torch.where(sc_g > 0.0, d2_g / torch.clamp(sc_g, min=1e-300), torch.full_like(d2_g, torch.inf))
                cost_g.masked_fill_(d2_g == 0.0, 0.0)
                w_g = torch.exp(-cost_g)
                if sort_on_gpu:
                    ix_s, ord_s = torch.sort(ix_g.to(torch.int32), dim=1)
                    idx_csr[sl] = ix_s.cpu().numpy()
                    wt[sl] = torch.gather(w_g, 1, ord_s).cpu().numpy()
                    del ix_s, ord_s
                else:
                    wt[sl] = w_g.cpu().numpy()
                del d2_g, ix_g, sc_g, cost_g, w_g
            del r2_g
        pre_sorted = sort_on_gpu
    else:
        for sl in blocks(n, k):
            wt[sl] = _kernel(d2[sl], radius[sl, None], radius[idx[sl]])
    wt[ambiguous] = 0.0
    if idx_csr is None:
        idx_csr = idx.astype(np.int32, copy=True) if n < (1 << 31) else idx.copy()
    indptr = np.arange(0, n * k + 1, k, dtype=np.int64 if n * k >= (1 << 31) else np.int32)
    edges = sparse.csr_matrix((wt.ravel(), idx_csr.ravel(), indptr), shape=(n, n))
    if pre_sorted:
        edges._has_sorted_indices = True
    del wt
    ties = None
    if len(ambiguous):
        ii, jj, data, shell_mass = [], [], [], []
        for row in ambiguous:
            dist = squared_norm(x - x[row])
            dist[dist <= zero] = 0.0
            dist[row] = np.inf
            cut = d2[row, -1]
            interior = dist < cut - tol
            shell = np.abs(dist - cut) <= tol
            fraction = (k - int(interior.sum())) / int(shell.sum())
            selected = np.flatnonzero(interior | shell)
            prob = _kernel(dist[selected], radius[row], radius[selected])
            mass = np.where(shell[selected], fraction, 1.0)
            prob *= mass
            shell_mass.append(mass / k)
            ii.append(np.full(len(selected), row, np.int32))
            jj.append(selected)
            data.append(prob)
        ids = np.concatenate(jj)
        edges += sparse.csr_matrix((np.concatenate(data), (np.concatenate(ii), ids)),
                                   shape=edges.shape)
        starts = np.cumsum([0] + list(map(len, jj)))
        ties = sparse.csr_matrix((np.concatenate(shell_mass), ids, starts),
                                 shape=(len(ambiguous), n))
    if len(ambiguous) or (edges.nnz and not np.all(edges.data)):
        edges.eliminate_zeros()
    if not edges.has_sorted_indices:
        edges.sort_indices()
    return Neighborhood(idx, d2, radius, edges, ambiguous, ties, stride)


def _closest_pair(x, a, b):
    """Exact closest pair of observations between two disjoint components."""
    i = a[int(np.argmin(squared_norm(x[a] - x[b].mean(axis=0))))]
    j = b[0]
    bound = np.inf
    while True:
        j = b[int(np.argmin(squared_norm(x[b] - x[i])))]
        i = a[int(np.argmin(squared_norm(x[a] - x[j])))]
        new = float(squared_norm((x[i] - x[j])[None])[0])
        if not new < bound:
            break
        bound = new
    if bound == 0.0:
        return 0.0, int(i), int(j)
    root = float(np.sqrt(bound))
    along = (x[j] - x[i]) / root
    pa = x[a] @ along
    pb = x[b] @ along
    reach = root * (1.0 + float(np.sqrt(EPS)))
    a_f = a[pa >= pb.min() - reach]
    b_f = b[pb <= pa.max() + reach]
    best = (bound, int(i), int(j))
    if not len(a_f) or not len(b_f):
        return best
    for sl in blocks(len(a_f), len(b_f)):
        d = cdist(x[a_f[sl]], x[b_f], "sqeuclidean")
        r, c = np.unravel_index(np.argmin(d), d.shape)
        cand = (float(d[r, c]), int(a_f[sl][r]), int(b_f[c]))
        if cand < best:
            best = cand
    return best


def _pairs_within(x, a, b, cap, hint):
    """All pairs between disjoint components a and b with squared distance <= cap."""
    d2_min, i0, j0 = hint
    if d2_min > cap:
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, empty_i, np.empty(0, dtype=np.float64)
    if d2_min > 0.0:
        along = (x[j0] - x[i0]) / float(np.sqrt(d2_min))
        pa = x[a] @ along
        pb = x[b] @ along
        reach = float(np.sqrt(cap)) * (1.0 + float(np.sqrt(EPS)))
        a_f = a[pa >= pb.min() - reach]
        b_f = b[pb <= pa.max() + reach]
    else:
        a_f, b_f = a, b
    if not len(a_f) or not len(b_f):
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, empty_i, np.empty(0, dtype=np.float64)
    ii, jj, vv = [], [], []
    for sl in blocks(len(a_f), len(b_f)):
        d = cdist(x[a_f[sl]], x[b_f], "sqeuclidean")
        r, c = np.nonzero(d <= cap)
        if len(r):
            ii.append(a_f[sl][r])
            jj.append(b_f[c])
            vv.append(d[r, c])
    if not ii:
        empty_i = np.empty(0, dtype=np.int64)
        return empty_i, empty_i, np.empty(0, dtype=np.float64)
    return np.concatenate(ii), np.concatenate(jj), np.concatenate(vv)


def _interfaces(x, labels, groups, local):
    """All nearest outgoing pairs of each component, including ties.

    A contact i -> j is a candidate for *both* components. A still
    unknown pair must be absent from both lists: its distance must be
    at least the last listed distance at each end. Consequently only
    those rows, on both sides of a cut, need a geometric pair search.
    """
    n = len(x)

    def nominations(cap=None):
        for sl in blocks(n, local.index.shape[1], item_bytes=32):
            other = labels[local.index[sl]] != labels[sl, None]
            row, rank = np.nonzero(other)
            i = row + sl.start
            yield i, local.index[i, rank], local.squared[i, rank]

    best = np.full(groups, np.inf)
    for i, j, dist in nominations():
        np.minimum.at(best, labels[i], dist)
        np.minimum.at(best, labels[j], dist)
    return _complete_interfaces(x, labels, local.squared[:, -1], best, nominations)


def _complete_interfaces(x, labels, kth, best, nominations):
    """Expand the shortlist by every other pair that can set an outgoing radius."""
    groups = len(best)
    n, d = x.shape
    error = 2 * max(n, d) * EPS * np.sqrt(np.max(squared_norm(x)))

    def limit(distance):
        # Each of two distances can move by the error of both endpoints.
        return (np.sqrt(distance) + 2 * error) ** 2

    cap = limit(best)
    source, target, values = [], [], []

    def collect(i, j, dist):
        keep = dist <= cap[labels[i]]
        source.append(i[keep])
        target.append(j[keep])
        values.append(dist[keep])

    for i, j, dist in nominations(cap):
        collect(i, j, dist)
        collect(j, i, dist)

    least = np.full(groups, np.inf)
    np.minimum.at(least, labels, kth)
    first = np.argmin(least)
    opposite = np.full(groups, least[first])
    opposite[first] = np.min(least[np.arange(groups) != first], initial=np.inf)
    # Expand once more for comparison of a listed and a recomputed distance.
    reach = limit(cap)
    need = np.flatnonzero(np.maximum(least, opposite) <= reach)
    if len(need):
        by_radius = np.argsort(kth, kind="stable")
        radii = kth[by_radius]
        for g in need:
            rows = by_radius[:np.searchsorted(radii, reach[g], side="right")]
            inside = labels[rows] == g
            a, b = rows[inside], rows[~inside]
            hint = _closest_pair(x, a, b)
            best[g] = min(best[g], hint[0])
            cap[g] = limit(best[g])
            collect(*_pairs_within(x, a, b, cap[g], hint))
    i, j, dist = map(np.concatenate, (source, target, values))
    keep = dist <= cap[labels[i]]
    i, j, dist = i[keep], j[keep], dist[keep]
    # A pair may be listed at both ends, or also found by the pair search.
    # It contributes exactly once to each component's outgoing mass.
    order = np.lexsort((dist, j, i, labels[i]))
    new = np.ones(len(order), dtype=bool)
    new[1:] = (np.diff(i[order]) != 0) | (np.diff(j[order]) != 0)
    take = order[new]
    return i[take], j[take], dist[take]


def _bridging(pairs, labels, groups, radius):
    a, b, dist = pairs
    length = np.sqrt(dist)
    wt = _kernel(dist, np.maximum(radius[a], length), np.maximum(radius[b], length))
    # One unit of bridge mass per component, divided over the shell.
    wt /= np.bincount(labels[a], minlength=groups)[labels[a]]
    return a, b, wt


def connected(x, matrix, local):
    """Extend bandwidth only enough to make each required bridge reciprocal."""
    graph = matrix.tocsr()
    groups, labels = csgraph.connected_components(graph)
    initial = groups
    while groups > 1:
        pairs = _interfaces(x, labels, groups, local)
        a, b, wt = _bridging(pairs, labels, groups, local.radius)
        # Reciprocal nominations describe one edge, not two bridges.
        edge = sparse.csr_matrix((wt, (a, b)), shape=graph.shape)
        graph = graph + edge.maximum(edge.T)
        previous = groups
        groups, labels = csgraph.connected_components(graph)
        if groups >= previous:
            raise ArithmeticError("Unable to connect the observation geometry")
    return graph, initial


def scale_csr_rows_inplace(data: np.ndarray, indptr: np.ndarray, scale: np.ndarray) -> None:
    """Multiply each CSR row i in data by scale[i] in bounded chunks (zero O(nnz) temp)."""
    n = len(scale)
    step = 4096
    for i0 in range(0, n, step):
        i1 = min(n, i0 + step)
        p0, p1 = int(indptr[i0]), int(indptr[i1])
        if p1 > p0:
            counts = np.diff(indptr[i0 : i1 + 1])
            data[p0:p1] *= np.repeat(scale[i0:i1], counts)


def scale_csr_cols_inplace(data: np.ndarray, indices: np.ndarray, scale: np.ndarray) -> None:
    """Multiply each CSR entry by scale[col] in bounded chunks (zero O(nnz) temp)."""
    nnz = len(data)
    step = 1 << 20
    for p0 in range(0, nnz, step):
        p1 = min(nnz, p0 + step)
        data[p0:p1] *= scale[indices[p0:p1]]


def normalized(w, *, inplace: bool = False):
    degree = np.asarray(w.sum(axis=1)).ravel()
    if np.any(degree <= 0):
        raise ValueError("Zero degree in transfer operator")
    inv_sqrt = 1.0 / np.sqrt(degree)
    if inplace and sparse.isspmatrix_csr(w):
        h = w
        if h.nnz:
            h.data = h.data.astype(np.float64, copy=False)
    else:
        src = w if sparse.isspmatrix_csr(w) else w.tocsr()
        h = sparse.csr_matrix(
            (src.data.astype(np.float64, copy=True), src.indices, src.indptr),
            shape=src.shape,
            copy=False,
        )
    if h.nnz:
        scale_csr_cols_inplace(h.data, h.indices, inv_sqrt)
        scale_csr_rows_inplace(h.data, h.indptr, inv_sqrt)
    return h, degree


def reversible(local):
    w = (local.directed + local.directed.T).tocsr()
    if w.nnz:
        w.data *= 0.5
    return w


@dataclass
class Transfer:
    weight: sparse.csr_matrix
    p: sparse.csr_matrix
    symmetric: sparse.csr_matrix
    degree: np.ndarray
    components: int
    stride: float = 1.0

    def for_modes(self, device):
        return self.symmetric

    def for_flow(self):
        return self

    @property
    def life(self):
        """Steps that a walker lives."""
        return self.stride * lifetime(len(self.degree))


def transport(x, local, *, consume_directed: bool = False) -> Transfer:
    """Mutual affinity and the symmetric Fokker-Planck density correction."""
    mutual = local.directed.minimum(local.directed.T)
    if consume_directed:
        local.directed = None
    w, components = connected(x, mutual, local)
    del mutual
    return _transfer(w, components, local.stride)


def _transfer(w, components, stride):
    w, _ = normalized(w, inplace=True)
    h, degree = normalized(w)
    p = _transition(w, degree)
    return Transfer(w, p, h, degree, components, stride)


def _transition(w, degree):
    p = sparse.csr_matrix(
        (w.data.astype(np.float64, copy=True), w.indices, w.indptr),
        shape=w.shape,
        copy=False,
    )
    if p.nnz:
        scale_csr_rows_inplace(p.data, p.indptr, 1.0 / degree)
    return p


class StagedTransfer(Transfer):
    """An owned connected graph. Retain one host matrix until flow.

    The density-corrected affinity suffices for all three products. A
    fallback that needs a host transition or symmetric operator can
    materialize it on demand. Once the last affinity consumer finishes,
    reuse its storage for the transition saved with the fitted model.
    """

    def __init__(self, weight, components, stride):
        self.weight, _ = normalized(weight, inplace=True)
        self.degree = np.asarray(self.weight.sum(axis=1)).ravel()
        if np.any(self.degree <= 0):
            raise ValueError("Zero degree in transfer operator")
        self.components = components
        self.stride = stride

    @cached_property
    def symmetric(self):
        return normalized(self.weight)[0]

    @cached_property
    def p(self):
        return _transition(self.weight, self.degree)

    def for_modes(self, device):
        from ._cosine import _workspace
        from .device import Connected, cuda_array, device_product

        cp, w = cuda_array(device), self.weight
        if cp is not None and device_product(w.data.nbytes + w.indices.nbytes):
            try:
                with _workspace(cp):
                    return Connected(cp, w, self.degree)
            except cp.cuda.memory.OutOfMemoryError:
                pass
        return self.symmetric

    def for_flow(self):
        """Consume the last affinity, reusing it as a Markov matrix."""
        if "p" not in self.__dict__:
            w = self.weight
            scale_csr_rows_inplace(w.data, w.indptr, 1.0 / self.degree)
            self.p = w
        self.weight = None
        return Transfer(None, self.p, None, self.degree, self.components, self.stride)


def edge_blocks(w, width):
    """Contiguous row ranges, bounded by an edge block or one long row."""
    from .geometry import rows_per_block

    count, ptr = rows_per_block(width), w.indptr
    lo = 0
    while lo < w.shape[0]:
        cap = int(ptr[lo]) + count
        hi = max(lo + 1, int(np.searchsorted(ptr, cap, side="right")) - 1)
        yield slice(lo, hi), slice(ptr[lo], ptr[hi])
        lo = hi
