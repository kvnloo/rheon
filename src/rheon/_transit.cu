// Symmetric scaling can round twice. Store the integer difference
// between the input and the result of undoing these two products.
extern "C" __global__ void encode_transfer(
    const int *ptr, const int *col, double *value, const double *inverse,
    signed char *suffix, int *fail, int symmetric, int n
) {
    long long i = ((long long)blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (i >= n) return;
    for (long long s=(long long)ptr[i]+(threadIdx.x&31); s<ptr[i+1]; s+=32) {
        double a = inverse[i], b = symmetric ? inverse[col[s]] : 1., x = value[s];
        double y = __dmul_rn(__dmul_rn(x, b), a);
        double z = __ddiv_rn(__ddiv_rn(y, a), b);
        if (!(x >= 0. && isfinite(x) && isfinite(y) && z >= 0. && isfinite(z))) {
            atomicExch(fail, 1);
            continue;
        }
        unsigned long long delta = (unsigned long long)__double_as_longlong(x)
                                 - (unsigned long long)__double_as_longlong(z);
        signed char saved = (signed char)delta;
        if ((unsigned long long)(long long)saved != delta) atomicExch(fail, 1);
        suffix[s] = saved;
        value[s] = y;
    }
}

extern "C" __global__ void decode_transfer(
    const int *ptr, const int *col, const double *value, const double *inverse,
    const signed char *suffix, double *restored, int symmetric, int n
) {
    long long i = ((long long)blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (i >= n) return;
    for (long long s=(long long)ptr[i]+(threadIdx.x&31); s<ptr[i+1]; s+=32) {
        double z = __ddiv_rn(value[s], inverse[i]);
        if (symmetric) z = __ddiv_rn(z, inverse[col[s]]);
        unsigned long long raw = (unsigned long long)__double_as_longlong(z);
        restored[s] = __longlong_as_double((long long)(raw + suffix[s]));
    }
}

// Preserve the one original host inner product, but form its second
// operand without a host copy of the column indices.
extern "C" __global__ void changes(
    const int *ptr, const int *col, const double *u, double *out, int n
) {
    long long i = ((long long)blockIdx.x*blockDim.x+threadIdx.x)/32;
    if (i >= n) return;
    for (long long s=(long long)ptr[i]+(threadIdx.x&31); s<ptr[i+1]; s+=32) {
        double diff = __dsub_rn(u[col[s]], u[i]);
        out[s] = __dmul_rn(diff, diff);
    }
}

// Write the transported velocities directly into their public row order.
extern "C" __global__ void scatter_rows(
    const double *x, const int *order, double *out, int width, int size
) {
    long long i = (long long)blockIdx.x*blockDim.x + threadIdx.x;
    if (i < size) out[order[i/width]*width+i%width] = x[i];
}
