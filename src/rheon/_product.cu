// Sparse matrix times a slab of double-precision columns. A warp owns
// one row of the result. Each of its lane groups sums disjoint edges,
// then the lanes for the same column reduce in a fixed binary tree.
// Use 64-bit products for dense row offsets even with 32-bit CSR indices.
using Word = unsigned long long;

// Some matrices place the column bits above the first half-word in
// the high bits left over by the range of the floating-point words.
// The integer subtraction at assembly and addition here lose no bits.
struct Edge {
    Index id;
    double weight;
};

__device__ inline Edge edge(const Index *column, const double *value, long long p, Word base) {
    if constexpr (Borrowed != 0) {
        constexpr int shift = 64 - (Borrowed ? Borrowed : 1);
        Word packed = reinterpret_cast<const Word *>(value)[p];
        Index id = reinterpret_cast<const unsigned short *>(column)[p] | ((packed >> shift) << 16);
        return {id, __longlong_as_double(base + (packed & (~0ull >> Borrowed)))};
    } else {
        return {column[p], value[p]};
    }
}

template<int Tile>
__device__ inline double dot(
    const Index *offset, const Index *column, const double *value,
    const double *x, long long row, int lane, int j, int width, long long pitch, Word base = 0
) {
    double sum = 0.;
    if (j < width) {
        // Overlap four independent column reads, but issue the fused
        // additions on the same lane in the original edge order.
        constexpr int Strip = 4, hop = 32 / Tile;
        long long p = (long long)offset[row] + lane / Tile, end = offset[row + 1];
        for (; p < end - (Strip - 1) * hop; p += Strip * hop) {
            Edge entries[Strip];
            double terms[Strip];
            #pragma unroll
            for (int s = 0; s < Strip; ++s)
                entries[s] = edge(column, value, p + s * hop, base);
            #pragma unroll
            for (int s = 0; s < Strip; ++s)
                terms[s] = x[entries[s].id * pitch + j];
            #pragma unroll
            for (int s = 0; s < Strip; ++s)
                sum = __fma_rn(entries[s].weight, terms[s], sum);
        }
        for (; p < end; p += hop) {
            Edge e = edge(column, value, p, base);
            sum = __fma_rn(e.weight, x[e.id * pitch + j], sum);
        }
    }
    #pragma unroll
    for (int delta = 16; delta >= Tile; delta /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, delta);
    return sum;
}

template<int Tile>
__global__ void product(
    const Index *offset, const Index *column, const double *value,
    const double *x, double *out, long long n, int width, long long pitch,
    long long step, const int *site, Word base
) {
    long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int j = blockIdx.y * Tile + lane % Tile;
    if (row >= n) return;
    double sum = dot<Tile>(offset, column, value, x, row, lane, j, width, pitch, base);
    if (site) row = site[row];
    if (lane < Tile && j < width) out[row * step + j] = sum;
}

// T_1(P) = P; after that replace T_{j-2} by 2 P T_{j-1} - T_{j-2}.
// Each lane reads and writes the old term at just its own output cell.
template<int Tile>
__global__ void series(
    const Index *offset, const Index *column, const double *value,
    const double *term, double *older, double *total, long long n,
    int width, long long pitch, int first, double constant, double weight
) {
    long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int j = blockIdx.y * Tile + lane % Tile;
    if (row >= n) return;
    double y = dot<Tile>(offset, column, value, term, row, lane, j, width, pitch);
    if (lane < Tile && j < width) {
        long long i = row * pitch + j;
        if (first) total[i] = __dmul_rn(constant, term[i]);
        else y = __dsub_rn(2 * y, older[i]);
        older[i] = y;
        total[i] = __dadd_rn(total[i], __dmul_rn(weight, y));
    }
}

// A lane owns one column and accumulates it over one strip of rows.
// A broadcast left operand is the stationary vector, used just once.
extern "C" __global__ void columns(
    const double *x, const double *y, double *out, long long n,
    long long width, int broadcast
) {
    long long first = (long long)blockIdx.x * blockDim.x;
    long long end = min(n, first + blockDim.x);
    for (long long j = (long long)blockIdx.y * blockDim.x + threadIdx.x;
         j < width; j += (long long)blockDim.x * gridDim.y) {
        double dot = 0., square = 0.;
        for (long long i = first; i < end; ++i) {
            double q = y[i * width + j];
            dot = __fma_rn(x[broadcast ? i : i * width + j], q, dot);
            square = __fma_rn(q, q, square);
        }
        long long start = (long long)blockIdx.x * 2 * width + j;
        out[start] = dot;
        out[start + width] = square;
    }
}

extern "C" __global__ void subtract_projection(
    double *x, const double *u, const double *dot, long long rows, long long width
) {
    long long pos = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    for (; pos < rows * width; pos += (long long)gridDim.x * blockDim.x)
        x[pos] = __dsub_rn(x[pos], __dmul_rn(u[pos / width], dot[pos % width]));
}

// One Chebyshev term on the interval mapped by x -> scale*x + shift.
// Read and then replace only this lane's previous output, as in series.
template<int Tile>
__global__ void advance(
    const Index *offset, const Index *column, const double *value,
    const double *x, double *older, long long n, double scale, double shift, int first,
    const int *site, Word base
) {
    long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (row >= n) return;
    double y = dot<Tile>(offset, column, value, x, row, lane, lane % Tile, Tile, Tile, base);
    if (site) row = site[row];
    if (lane < Tile) {
        long long i = row * Tile + lane;
        double t = __fma_rn(scale, y, shift * x[i]);
        older[i] = first ? t : t - older[i];
    }
}

// One lane per (site, mode). The arithmetic error radius depends on
// the final bits of a small residual, so use the original CSR order
// and round the multiply separately, rather than using dot() above.
extern "C" __global__ void residual(
    const Index *ptr, const Index *col, const double *w,
    const double *x, const double *e, const double *gamma,
    double *out, long long n, int width
) {
    long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n * width) return;
    long long i = at / width;
    int t = at % width;
    double y = 0., z = 0.;
    for (long long p = ptr[i]; p < ptr[i+1]; ++p) {
        double term = __dmul_rn(w[p], x[(long long)col[p] * width + t]);
        y = __dadd_rn(y, term);
        z = __dadd_rn(z, fabs(term));
    }
    double rhs = __dmul_rn(x[at], e[t]);
    double roundoff = __dmul_rn(gamma[i], __dadd_rn(z, fabs(rhs)));
    out[at] = __dadd_rn(fabs(__dsub_rn(y, rhs)), roundoff);
}

// Normalize by the column first and then the row, with independent
// rounding. Every entry stays in its original summation position.
extern "C" __global__ void normalize(
    const Index *ptr, const Index *col, double *data,
    const double *left, const double *right, long long n
) {
    long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int t = threadIdx.x & 31;
    if (i >= n) return;
    for (long long s = (long long)ptr[i]+t; s < ptr[i+1]; s += 32) {
        double v = data[s];
        if (right) v = __dmul_rn(v, right[col[s]]);
        data[s] = __dmul_rn(v, left[i]);
    }
}

// Insert a diagonal into a sorted off-diagonal graph. Reject the
// layout if a stored term would disappear in the sparse subtraction.
extern "C" __global__ void shift_rows(
    const Index *ptr, const Index *col, const double *data,
    const double *diag, double scale, Index *offset, Index *target,
    double *value, int *invalid, long long n
) {
    long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int t = threadIdx.x & 31;
    if (i >= n) return;
    long long start = ptr[i], end = ptr[i+1];
    if (!t) {
        offset[i] = start + i;
        if (i+1 == n) offset[n] = end + n;
        long long lo = start, hi = end;
        while (lo < hi) {
            long long mid = (lo + hi)/2;
            if (col[mid] < i) lo = mid+1;
            else hi = mid;
        }
        if ((lo < end && col[lo] == i) || !(diag[i] > 0.) || !isfinite(diag[i]))
            atomicExch(invalid, 1);
        target[lo+i] = i;
        value[lo+i] = diag[i];
    }
    for (long long s = start+t; s < end; s += 32) {
        Index j = col[s];
        if (j == i) continue;
        long long at = s+i+(j > i);
        double v = __dmul_rn(-scale, data[s]);
        if (v == 0. || !isfinite(v)) atomicExch(invalid, 1);
        target[at] = j;
        value[at] = v;
    }
}
