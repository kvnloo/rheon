// The block owns 256 rows. A warp is divided into equal lanes per
// column and rows are distributed among the lane groups. All sums
// use a fixed binary tree within a warp and then increasing warp order.
constexpr int Block = 256;
constexpr int Warps = Block / 32;

__device__ double within_warp(double x, int tile) {
    for (int step = 16; step >= tile; step >>= 1)
        x += __shfl_down_sync(0xffffffffu, x, step);
    return x;
}

// First pass: column products p' A p. Second pass: add the search
// direction, subtract its image and accumulate squared residuals.
extern "C" __global__ void move(
    const double *direction, const double *image, double *residual,
    double *value, double *partial, const double *gain, const double *amplitude,
    long long n, int m, int tile, int update, int logarithmic
) {
    int t = threadIdx.x, j = t % tile;
    long long start = (long long)blockIdx.x * Block;
    double sum = 0.;
    if (j < m) {
        double rate = update ? gain[j] : 0.;
        double change = update && !logarithmic ? rate * amplitude[j] : rate;
        for (long long i = start + t / tile; i < min(start + Block, n); i += Block / tile) {
            long long a = i * m + j;
            double p = direction[a], v = image[a];
            if (update) {
                double r = __fma_rn(-rate, v, residual[a]);
                residual[a] = r;
                value[a] = __fma_rn(change, p, value[a]);
                sum = __fma_rn(r, r, sum);
            } else {
                sum = __fma_rn(p, v, sum);
            }
        }
    }
    sum = within_warp(sum, tile);
    __shared__ double cache[Block];
    if (t % 32 < tile) cache[t / 32 * tile + j] = sum;
    __syncthreads();
    if (t < m) {
        sum = 0.;
        for (int w = 0; w < Warps; ++w) sum += cache[w * tile + t];
        partial[(long long)blockIdx.x * m + t] = sum;
    }
}

extern "C" __global__ void reduce_columns(
    const double *partial, double *out, long long blocks, int m, int norm
) {
    int t = threadIdx.x, j = blockIdx.x;
    double sum = 0.;
    for (long long b = t; b < blocks; b += Block) sum += partial[b * m + j];
    sum = within_warp(sum, 1);
    __shared__ double cache[Warps];
    if (t % 32 == 0) cache[t / 32] = sum;
    __syncthreads();
    if (t == 0) {
        sum = 0.;
        for (int w = 0; w < Warps; ++w) sum += cache[w];
        out[j] = norm ? sqrt(sum) : (sum > 0. && isfinite(sum) ? 1. / sum : 0.);
    }
}

// For a column with unit residual norm, divide its iterate by the new
// residual norm c. The search direction becomes r/c + c*p. For an
// ordinary right side the iterate is kept in physical units instead.
extern "C" __global__ void rescale(
    double *direction, double *residual, double *value, double *result,
    const double *gain, const double *length, const double *amplitude,
    unsigned *active, long long n, int m, int tile, double tolerance,
    int last, int logarithmic
) {
    int t = threadIdx.x, j = t % tile;
    long long start = (long long)blockIdx.x * Block;
    unsigned live = 0;
    if (j < m) {
        double c = length[j], scale = amplitude[j];
        bool valid = gain[j] > 0. && isfinite(gain[j]) && isfinite(c) && isfinite(scale);
        bool stop = !valid || c == 0. || (!logarithmic && scale * c <= tolerance);
        for (long long i = start + t / tile; i < min(start + Block, n); i += Block / tile) {
            long long a = i * m + j;
            double x = value[a];
            if (result[a] == -1. / 0.) {
                bool done = stop || (logarithmic && (last || x > c / tolerance));
                if (!done) live = 1;
                if (done || last) {
                    if (!valid) result[a] = 0. / 0.;
                    else if (logarithmic) result[a] = x > 0. ? log(x) + scale : 0. / 0.;
                    else result[a] = x;
                } else if (logarithmic) {
                    value[a] = x / c;
                }
            }
            if (logarithmic && result[a] != -1. / 0.) value[a] = 0.;
            if (stop) {
                residual[a] = direction[a] = 0.;
            } else {
                double r = residual[a] / c;
                residual[a] = r;
                direction[a] = __fma_rn(direction[a], c, r);
            }
        }
    }
    __shared__ unsigned need[Block];
    need[t] = live;
    __syncthreads();
    if (t < m) {
        unsigned any = 0;
        for (int a = t; a < Block; a += tile) any |= need[a];
        if (any) atomicOr(active + t, 1u);
    }
}

// Add the logarithms of successively smaller residual norms with
// compensation. Their product need not be representable as a double.
extern "C" __global__ void advance(double *scale, double *lost, const double *length,
                                   int m, int logarithmic) {
    int j = threadIdx.x;
    if (j >= m || !(length[j] > 0.)) return;
    if (logarithmic) {
        double r = log(length[j]) - lost[j];
        double x = scale[j] + r;
        lost[j] = (x - scale[j]) - r;
        scale[j] = x;
    } else {
        scale[j] *= length[j];
    }
}

// Evaluate both scalar Markov products used by the physical residual.
// Preserve CSR order and independent rounding of multiplication and
// addition, even where cancellation makes a residual only a few ulps.
extern "C" __global__ void drift(
    const int *ptr, const int *ids, const double *weight, const double *field,
    double *out, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double sum = 0., absolute = 0.;
    for (int j = ptr[i]; j < ptr[i + 1]; ++j) {
        double x = field[ids[j]], w = weight[j];
        sum = __dadd_rn(sum, __dmul_rn(w, x));
        absolute = __dadd_rn(absolute, __dmul_rn(w, fabs(x)));
    }
    out[i] = sum;
    out[(long long)n + i] = absolute;
}


// Exact overflow/underflow-safe log-resolvent Bellman operator & Newton residual for one pole:
//   w[i] = log(delta_{i, pole} + sum_j P_{ij} exp(z[j] - decay))
//   r[i] = w[i] - z[i]
extern "C" __global__ void log_resolvent_eval(
    const int *ptr, const int *ids, const double *weight,
    const double *z, double *w, double *r,
    long long pole, double decay, double *block_err, int n
) {
    int t = threadIdx.x;
    long long i = (long long)blockIdx.x * Block + t;
    double err = 0.;
    if (i < n) {
        int a = ptr[i], b = ptr[i + 1];
        double mx = -1. / 0.;
        for (int k = a; k < b; ++k) {
            double v = z[ids[k]];
            if (v > mx) mx = v;
        }
        double s = 0.;
        if (isfinite(mx)) {
            for (int k = a; k < b; ++k) {
                s += weight[k] * exp(z[ids[k]] - mx);
            }
        }
        double wi = (s > 0.) ? (mx - decay + log(s)) : (-1. / 0.);
        if (i == pole) {
            if (wi <= 0.) wi = log1p(exp(wi));
            else wi = wi + log1p(exp(-wi));
        }
        w[i] = wi;
        double zi = z[i];
        double ri = wi - zi;
        r[i] = ri;
        err = (isfinite(wi) && isfinite(zi)) ? fabs(ri) / fmax(1., fabs(wi)) : 1.;
    }
    __shared__ double smax[Block];
    smax[t] = err;
    __syncthreads();
    for (int s = Block / 2; s > 0; s >>= 1) {
        if (t < s && smax[t + s] > smax[t]) smax[t] = smax[t + s];
        __syncthreads();
    }
    if (t == 0) block_err[blockIdx.x] = smax[0];
}

// Exact log-space Newton Jacobian matvec:
//   out[i] = v[i] - sum_j (P_{ij} * exp(z[j] - decay - w[i])) * v[j]
// Every transition weight lies strictly in [0, 1] with row sum <= exp(-decay) < 1,
// immune to overflow/underflow even at z ~ -100,000.
extern "C" __global__ void log_resolvent_jac_mv(
    const int *ptr, const int *ids, const double *weight,
    const double *z, const double *w, const double *v,
    double *out, double decay, int n
) {
    long long i = (long long)blockIdx.x * Block + threadIdx.x;
    if (i >= n) return;
    int a = ptr[i], b = ptr[i + 1];
    double wi = w[i];
    double acc = 0.;
    if (isfinite(wi)) {
        for (int k = a; k < b; ++k) {
            int j = ids[k];
            double pw = weight[k] * exp(z[j] - decay - wi);
            acc = __fma_rn(pw, v[j], acc);
        }
    }
    out[i] = v[i] - acc;
}
