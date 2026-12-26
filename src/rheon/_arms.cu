// Parallel reconstruction of an ordered forest. Each edge i makes
// exactly one new component with label n+i; no sample is elided.
namespace Forest {
__device__ __forceinline__ int tid() { return blockIdx.x * blockDim.x + threadIdx.x; }
__device__ __forceinline__ int root(int *p, int v) {
    int next;
    while ((next = atomicAdd(p + v, 0)) != v) {
        int skip = atomicAdd(p + next, 0);
        if (skip != next) atomicMin(p + v, skip);
        v = skip;
    }
    return v;
}
}
extern "C" __global__ void trees(int *p, int *top, int size) {
    int v = Forest::tid();
    if (v < size) {
        p[v] = v;
        top[v] = -1;
    }
}
extern "C" __global__ void join_lower(const int *a, const int *b, int *p, int bit, int n) {
    int i = Forest::tid();
    if (i >= n - 1 || (i & bit)) return;
    int x = a[i], y = b[i];
    while (true) {
        x = Forest::root(p, x);
        y = Forest::root(p, y);
        if (x == y) return;
        int u = max(x, y), v = min(x, y);
        if (atomicCAS(p + u, u, v) == u) return;
    }
}
extern "C" __global__ void name_lower(const int *a, int *p, int *top, int bit, int n) {
    int i = Forest::tid();
    if (i < n - 1 && !(i & bit)) atomicMax(top + Forest::root(p, a[i]), i + n);
}
extern "C" __global__ void lift_upper(int *a, int *b, int *p, const int *top, int bit, int n) {
    int i = Forest::tid();
    if (i >= n - 1 || !(i & bit)) return;
    int x = top[Forest::root(p, a[i])], y = top[Forest::root(p, b[i])];
    if (x >= 0) a[i] = x;
    if (y >= 0) b[i] = y;
}
// Walk the merge tree from the root. The two events of each node
// surround its descendants. Each leaf contributes exactly one.
extern "C" __global__ void tour(const int *a, const int *b, int *p, int2 *next, int n) {
    int i = Forest::tid();
    if (i >= n) return;
    next[2 * i] = make_int2(2 * i + 1, 1);
    if (i < n - 1) {
        int x = a[i], y = b[i], g = n + i;
        p[x] = p[y] = g;
        next[2 * g] = make_int2(2 * x, 0);
        next[2 * x + 1] = make_int2(2 * y, 0);
        next[2 * y + 1] = make_int2(2 * g + 1, 0);
    } else {
        int last = 2 * n - 2;
        p[last] = last;
        next[2 * last + 1] = make_int2(2 * last + 1, 0);
    }
}
extern "C" __global__ void sum_path(const int2 *path, int2 *out, int count) {
    int i = Forest::tid();
    if (i < count) {
        int2 a = path[i], b = path[a.x];
        out[i] = make_int2(b.x, a.y + b.y);
    }
}
// Flatten the binary chains with a common pass height. Only each
// chain's top is a component in its own right at this height.
extern "C" __global__ void parts(const int2 *path, const int *p, const long long *lev, int *start,
                                 int *size, int *visit, int2 *group, int n) {
    int i = Forest::tid();
    if (i >= 2 * n - 1) return;
    int u = n - path[2 * i].y, s = path[2 * i].y - path[2 * i + 1].y;
    start[i] = u;
    size[i] = s;
    bool flat = i >= n && lev[i - n] == lev[p[i] - n] && i != p[i];
    if (i < n) visit[u] = i;
    group[i] = make_int2(flat ? p[i] : i, flat ? 0 : s);
}
extern "C" __global__ void eligible(const int *p, const int *start, const int *size, const int2 *group,
                                    const long long *sum, const long long *level, long long high,
                                    long long *excess, int *count, int least, int n) {
    int i = Forest::tid();
    if (i >= 2 * n - 2) return;
    if (group[i].x != i) {
        excess[i] = 0;
        return;
    }
    int pass = group[p[i]].x;
    long long low = high + 1 - level[pass - n];
    long long extra = sum[start[i] + size[i]] - sum[start[i]] - size[i] * low;
    excess[i] = extra;
    if (2ll * size[i] >= least) atomicAdd(count + pass, 1);
}
extern "C" __global__ void flatten(const int2 *input, int2 *output, int count) {
    int i = Forest::tid();
    if (i >= count) return;
    int2 x = input[i];
    output[i] = make_int2(input[x.x].x, x.y);
}
// An earlier split inside a child leaves a marker strictly inside
// that child's interval. Every boundary belongs to just one join.
extern "C" __global__ void split_at(const int *b, const int *start, const int *count, int *marks, int n) {
    int i = Forest::tid();
    if (i < n - 1 && count[n + i] > 1) marks[start[b[i]]] = 1;
}
extern "C" __global__ void terminals(const int *p, const int *start, const int *size, const int2 *g,
                                     const int *count, const int *markers, unsigned char *out, int least, int n) {
    int i = Forest::tid();
    if (i >= 2 * n - 2) return;
    out[i] = g[i].x == i && 2ll * size[i] >= least && count[g[p[i]].x] > 1 &&
             markers[start[i]] == markers[start[i] + size[i] - 1];
}
// A representative keeps its PRE-join size until all passes at this
// level have opened. The largest entering component wins a chain.
extern "C" __global__ void sizes(const int *p, const int2 *g, int *up, int *winner, int n) {
    int i = Forest::tid();
    if (i < 2 * n - 1) {
        winner[i] = g[i].y;
        up[i] = g[p[i]].y == 0 ? p[i] : i;
    }
}
extern "C" __global__ void largest(const int *up, int *out, int *winner, int n) {
    int i = Forest::tid();
    if (i >= 2 * n - 1) return;
    int a = up[i];
    out[i] = up[a];
    if (a != i) atomicMax(winner + a, atomicAdd(winner + i, 0));
}
// Switching two children translates each entire interval by the
// length of the other. All ancestor translations are additive.
extern "C" __global__ void shifts(const int *a, const int *b, const int *size, const int *winner,
                                  int2 *next, int n) {
    int t = Forest::tid();
    if (t >= n) return;
    if (t == n - 1) {
        next[2 * n - 2] = make_int2(2 * n - 2, 0);
        return;
    }
    int x = a[t], y = b[t];
    bool swap = winner[x] < winner[y];
    next[x] = make_int2(n + t, swap ? size[y] : 0);
    next[y] = make_int2(n + t, swap ? -size[x] : 0);
}
