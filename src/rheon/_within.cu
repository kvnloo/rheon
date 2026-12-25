// Direct within-block distances in the same lexicographic order as pdist.
// A complete block of sites at a time: an upper-triangular matrix without
// the diagonal. Each thread accumulates features in their input order.
extern "C" __global__ void within(const double *x, double *out,
                                 long long pairs, long long width, long long d) {
    long long sample = blockIdx.x;
    x += sample * width * d;
    out += sample * pairs;
    for (long long p = blockIdx.y * blockDim.x + threadIdx.x; p < pairs; p += gridDim.y * blockDim.x) {
        // Count from the opposite corner, where the rows have lengths
        // 1, 2, ... . The largest possible triangle fits a memory tile.
        long long t = pairs - 1 - p;
        long long side = (long long) ((sqrt(8.0 * t + 1.0) - 1.0) / 2.0);
        long long i = width - 2 - side, j = width - 1 - (t - side * (side + 1) / 2);
        double sum = 0.0;
        for (long long l = 0; l < d; ++l) {
            double diff = x[i * d + l] - x[j * d + l];
            sum = __dadd_rn(sum, __dmul_rn(diff, diff));
        }
        out[p] = sum;
    }
}

// IEEE double keys of nonnegative distances have the same order as
// unsigned integers. Select the requested rank one byte at a time.
// Tiles visit the whole row; no entry outside the prefix can occupy
// the remaining rank. The histogram has one bin per byte value.
using Key = unsigned long long;

extern "C" __global__ void histogram(const double *distance, const Key *prefix,
                                      int *counts, int length, int shift) {
    __shared__ int bins[256];
    int row = blockIdx.x, t = threadIdx.x;
    int start = blockIdx.y * blockDim.x + t;
    int step = gridDim.y * blockDim.x;
    Key high = shift == 56 ? 0 : prefix[row] >> (shift + 8);
    bins[t] = 0;
    __syncthreads();
    for (int j = start; j < length; j += step) {
        Key word = Key(__double_as_longlong(distance[row * length + j])) >> shift;
        if ((word >> 8) == high) {
            unsigned digit = word & 255u;
#if __CUDA_ARCH__ >= 700
            unsigned eq = __match_any_sync(__activemask(), digit);
            if (__ffs(eq) == (t & 31) + 1) atomicAdd(bins + digit, __popc(eq));
#else
            atomicAdd(bins + digit, 1);
#endif
        }
    }
    __syncthreads();
    counts[(row * gridDim.y + blockIdx.y) * 256 + t] = bins[t];
}

extern "C" __global__ void select_byte(Key *prefix, int *remaining, const int *counts,
                                        int pieces, int rank, int shift) {
    __shared__ int sum[256];
    int row = blockIdx.x, t = threadIdx.x, number = 0;
    int wanted = shift == 56 ? rank : remaining[row];
    for (int j = 0; j < pieces; ++j)
        number += counts[(row * pieces + j) * 256 + t];
    sum[t] = number;
    __syncthreads();
    for (int s = 1; s < 256; s *= 2) {
        int add = t >= s ? sum[t-s] : 0;
        __syncthreads();
        sum[t] += add;
        __syncthreads();
    }
    int below = sum[t] - number;
    if (below < wanted && wanted <= sum[t]) {
        prefix[row] = (shift == 56 ? 0 : prefix[row]) | (Key(t) << shift);
        remaining[row] = wanted - below;
    }
}

extern "C" __global__ void shortfall(const double *distance, const Key *prefix,
                                      double *sums, int length) {
    __shared__ double warp[8];
    int row = blockIdx.x, t = threadIdx.x;
    double pivot = __longlong_as_double(prefix[row]);
    double acc = 0.;
    for (int j = blockIdx.y * blockDim.x + t; j < length; j += gridDim.y * blockDim.x) {
        double gap = fmax(0., pivot - distance[row * length + j]);
        acc += gap * gap;
    }
    for (int s = 16; s; s /= 2) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (!(t & 31)) warp[t >> 5] = acc;
    __syncthreads();
    if (t < 32) {
        acc = t < 8 ? warp[t] : 0.;
        for (int s = 16; s; s /= 2) acc += __shfl_down_sync(0xffffffffu, acc, s);
        if (!t) sums[row * gridDim.y + blockIdx.y] = acc;
    }
}
