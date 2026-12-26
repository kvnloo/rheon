// All sites of a planned pass. The host uses counts only when every
// certificate, including component identity, succeeds. No kernel tests a dip.
// See _slices.py for the roundoff bounds. Host signed indices and sums fit
// because a batch holds at most one block of double distances.

// Separate a pass's members, its neighbors and its lower peak. Radial
// keys drop a few low bits; verify the proposed order on the full words.
extern "C" __global__ void keys(const double *x, const int *label, const int *site, const int *end,
                                const double *point, const double *peak, const int *limits, double *dst,
                                unsigned long long *key, int n, int d, int bits, int *group) {
    int r = blockIdx.x, low = r & 1, lo = r ? end[r - 1] : 0, hi = end[r];
    const double *ref = (low ? peak : point) + (r >> 1) * d;
    for (int a = lo + threadIdx.x + blockIdx.y * blockDim.x; a < hi; a += blockDim.x * gridDim.y) {
        int i = site[a], marker = label[i];
        double s = 0.;
        for (int c = 0; c < d; ++c) {
            double u = x[c * n + i] - ref[c];
            s = __fma_rn(u, u, s);
        }
        int own = marker >= limits[4 * (r >> 1)] && marker < limits[4 * (r >> 1) + 2];
        int tag = 3 * (r >> 1) + (low ? 2 : !own);
        dst[a] = s;
        group[a] = tag;
        key[a] = ((unsigned long long)tag << (64 - bits)) +
                 ((unsigned long long)__double_as_longlong(s) >> bits);
    }
}
extern "C" __global__ void arrange(const int *site, const double *dist, const long long *order, int *ids,
                                   double *sorted, const int *group, int *tags, int count) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a < count) {
        int s = order[a];
        ids[a] = site[s];
        sorted[a] = dist[s];
        tags[a] = group[s];
    }
}
extern "C" __global__ void segments(const int *group, const long long *order, int *begin, int rows,
                                    int count) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t > rows) return;
    int lo = 0, hi = count;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (group[order[mid]] < t)
            lo = mid + 1;
        else
            hi = mid;
    }
    begin[t] = lo;
}
__device__ int take_until(const double *sorted, int lo, int hi, double cut) {
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (sorted[mid] <= cut)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}
// Both sides together must fill precisely the requested rank. Allow
// arbitrary order inside a ball except at the lower peak, where the
// identical order is needed for the host principal direction.
extern "C" __global__ void radius(const int *begin, const int *limits, const double *sorted,
                                  double *squared, int *rows, int *bad, double same, double guard,
                                  double tiny) {
    int r = blockIdx.x, top = limits[4 * r + 3], lo = begin[3 * r], hi = begin[3 * r + 1];
    if (hi - lo < top) {
        if (!threadIdx.x) bad[r] = 1;
        return;
    }
    double a = sorted[lo + top - 1], rad = a / same;
    if (!(rad > sqrt(tiny) && rad < sqrt(1. / tiny)) ||
        (hi - lo > top && sorted[lo + top] * same <= a * (1 + guard))) {
        if (!threadIdx.x) bad[r] = 1;
        return;
    }

    for (int g = 0; g < 3; ++g) {
        int first = begin[3 * r + g], end = begin[3 * r + g + 1],
            stop = take_until(sorted, first, end, rad);
        if (!threadIdx.x) {
            rows[6 * r + 2 * g] = first;
            rows[6 * r + 2 * g + 1] = stop;
        }
        int error = 0;
        for (int t = first + threadIdx.x; t < end; t += blockDim.x) {
            double d = sorted[t];
            if (t < stop) {
                if (!(d < rad * (1 - guard)) || (g == 0 && d > a)) error = 1;
                if (g == 2 && t > first && !(d - sorted[t - 1] > guard * (d + tiny))) error = 1;
            } else if (!(d > rad * (1 + guard)))
                error = 1;
        }
        if (error) atomicExch(bad + r, 1);
    }
    if (!threadIdx.x) {
        if (rows[6 * r + 1] - lo != top || rows[6 * r + 5] <= rows[6 * r + 4]) atomicExch(bad + r, 1);
        squared[r] = rad;
    }
}

constexpr double Eps = 0x1p-52;
constexpr int Threads = 128;
__device__ double sum_warp(double a) {
    for (int j = 16; j; j /= 2) a += __shfl_down_sync(0xffffffff, a, j);
    return a;
}
__device__ double add_all(double a) {
    __shared__ double partial[4];
    int t = threadIdx.x;
    a = sum_warp(a);
    if (!(t % 32)) partial[t / 32] = a;
    __syncthreads();
    a = sum_warp(t < 4 ? partial[t] : 0.);
    __syncthreads();
    return a;
}
// Bounded coordinates are displacements from the original centers, scaled to the unit ball.
extern "C" __global__ void means(const double *x, const int *ids, const int *window, const int *label,
                                 const int *limits, const double *point, const double *rad, int *bad,
                                 double *left, double *axis, int n, int d) {
    int r = blockIdx.x, c = blockIdx.y, t = threadIdx.x;
    int lo = window[6 * r], hi = window[6 * r + 1];
    if (lo >= hi) return;
    double scale = .5 / sqrt(rad[r]), p = point[r * d + c], a = 0., b = 0., count = 0.;
    for (int j = lo + t; j < hi; j += Threads) {
        int i = ids[j];
        double v = (x[c * n + i] - p) * scale;
        if (label[i] < limits[4 * r + 1]) {
            a += v;
            count += 1.;
        } else
            b += v;
    }
    a = add_all(a);
    b = add_all(b);
    count = add_all(count);
    if (!t) {
        if (!(count > 0. && count < hi - lo)) {
            atomicExch(bad + r, 1);
            return;
        }
        left[r * d + c] = a / count;
        axis[r * d + c] = b / (hi - lo - count) - a / count;
    }
}
// info holds the common scale, the separation of the means, an upper
// bound for a projection error and one for a transverse square error.
extern "C" __global__ void direction(const int *window, const double *rad, const double *principal,
                                     int *bad, double *axis, double4 *info, int m, int d) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= m || bad[r]) return;
    axis += r * d;
    principal += r * d;
    window += 6 * r;
    double norm = 0., unit = 0.;
    for (int c = 0; c < d; ++c) {
        norm += axis[c] * axis[c];
        unit += principal[c] * principal[c];
    }
    double length = sqrt(norm), e = (2 * d + 4) * Eps;
    // One norm-bounded mean on each side. Two possible orders, at most n terms each.
    int count = max(window[1] - window[0], window[5] - window[4]);
    double mu = 2. * (count + 4.) * Eps;
    double delta = 2. * mu + 4. * Eps;
    double guard = delta + 6. * e;
    if (!(unit <= 4.) || !(length > guard)) {
        bad[r] = 1;
        return;
    }
    double angle = 2. * delta / (length - guard) + 4. * e;
    double proj = 2. * mu + 3. * angle + 16. * e;
    // Account also for adding a segment offset to the temporary sorting keys.
    double err = proj + 8. * (r + 1) * Eps;
    double cross = 8. * mu + 10. * proj + 64. * e;
    for (int c = 0; c < d; ++c) axis[c] /= length;
    info[r] = make_double4(.5 / sqrt(rad[r]), length, err, cross);
}
extern "C" __global__ void project(const double *x, const int *ids, const int *tags, const int *window,
                                   const double *point, const double *peak, const double *left,
                                   const double *axis, const double *principal, const double4 *info,
                                   double *position, double *key, int *bad, int n, int d, int size) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= size) return;
    int g = tags[j], r = g / 3, l = g % 3;
    // Projections in (-3,3) sort before the sentinel 4 in each
    // disjoint segment of width 8. A failed segment keeps its size.
    key[j] = 8. * r + 4.;
    if (j >= window[2 * g + 1] || atomicAdd(bad + r, 0)) return;
    int site = ids[j];
    double a = 0., scale = info[r].x;
    const double *origin = (l == 2 ? peak : point) + r * d;
    const double *dir = (l == 2 ? principal : axis) + r * d;
    for (int c = 0; c < d; ++c) {
        double v = (x[c * n + site] - origin[c]) * scale;
        if (l != 2) v -= left[r * d + c];
        a = __fma_rn(v, dir[c], a);
    }
    if (!(fabs(a) < 3.)) {
        atomicExch(bad + r, 1);
        return;
    }
    position[j] = l == 2 ? fabs(a) : a;
    if (!l) key[j] = 8. * r + a;
}
__device__ int mass(int j, int k) { return j ? k << (j - 1) : 0; }
// Select the widest candidate among all possibly eligible slices. It
// must be surely eligible, wider than every rival, and separated at
// both boundaries from the cells inside. Interior ties do not matter.
extern "C" __global__ void slots(const int *window, const double4 *info, const double *pos,
                                 const long long *order, int *bad, int *chosen, double2 *edge, int k,
                                 int levels) {
    int s = blockIdx.x, r = s / levels, c = mass(s % levels, k), t = threadIdx.x;
    int lo = window[6 * r], hi = window[6 * r + 1];
    if (!t) chosen[s] = -1;
    __shared__ int skip;
    if (!t) skip = atomicAdd(bad + r, 0);
    __syncthreads();
    if (skip || !hi || c > (hi - lo) / 2) return;
    const double4 f = info[r];
    const double m = 2. * f.y, e = f.z;
    __shared__ double widths[Threads];
    __shared__ int loc[Threads];
    double best = -1.;
    int at = -1;
    for (int a = lo + t; a < hi - 1 - c; a += Threads) {
        double left = pos[order[a]], right = pos[order[a + c + 1]];
        if (left + right >= -4. * e && left + right <= m + 4. * e && right - left > best) {
            best = right - left;
            at = a;
        }
    }
    widths[t] = best;
    loc[t] = at;
    __syncthreads();
    for (int b = Threads / 2; b; b /= 2) {
        if (t < b && widths[t + b] > widths[t]) {
            widths[t] = widths[t + b];
            loc[t] = loc[t + b];
        }
        __syncthreads();
    }
    at = loc[0];
    best = widths[0];
    if (at == -1) return;
    double left = pos[order[at]], right = pos[order[at + 1 + c]];
    if (!t) {
        if (!(best > 2. * e) || left + right <= 4. * e || left + right >= m - 4. * e)
            atomicExch(bad + r, 1);
        if (c && (!(pos[order[at + 1]] - left > 2. * e) || !(right - pos[order[at + c]] > 2. * e)))
            atomicExch(bad + r, 1);
        chosen[s] = at;
        edge[s] = make_double2(left, right);
    }
    for (int a = lo + t; a < hi - 1 - c; a += Threads) {
        if (a == at) continue;
        double l = pos[order[a]], u = pos[order[a + c + 1]];
        if (l + u >= -4. * e && l + u <= m + 4. * e && !(u - l < best - 4. * e)) atomicExch(bad + r, 1);
    }
}

// One warp per feature of each chosen slice. Compute the two means
// after checking the peak slice has unambiguous membership.
extern "C" __global__ void centers(const double *x, const int *ids, const int *window, const double *point,
                                   const double *peak, const double4 *info, const double *pos,
                                   const long long *order, const int *chosen, const double2 *edge, int *bad,
                                   double *sums, int n, int d, int k, int levels, double same, int jobs) {
    int lane = threadIdx.x % 32, task = blockIdx.x * 4 + threadIdx.x / 32;
    if (task >= jobs) return;
    int s = task / d, c = task % d, r = s / levels, inside = mass(s % levels, k);
    int t = chosen[s];
    if (t < 0) return;
    int lo = window[6 * r + 4], hi = window[6 * r + 5];
    double scale = info[r].x;
    double total = 0.;
    for (int i = lane; i < inside; i += 32) {
        int site = ids[order[t + 1 + i]];
        total += (x[c * n + site] - point[r * d + c]) * scale;
    }
    total = sum_warp(total);
    if (!lane) sums[2 * s * d + c] = inside ? total / inside : 0.;
    double half = (edge[s].y - edge[s].x) * (.5 * same);
    total = 0.;
    double count = 0.;
    for (int i = lo + lane; i < hi; i += 32) {
        if (c == 0 && !(fabs(pos[i] - half) > 2. * info[r].z)) atomicExch(bad + r, 1);
        if (pos[i] <= half) {
            total += (x[c * n + ids[i]] - peak[r * d + c]) * scale;
            count += 1.;
        }
    }
    count = sum_warp(count);
    total = sum_warp(total);
    if (!lane) {
        if (!count) {
            atomicExch(bad + r, 1);
            count = 1.;
        }
        sums[(2 * s + 1) * d + c] = total / count;
    }
}
__device__ double offset2(const double *x, int i, int n, int d, const double *point, const double *mean,
                          const double *axis, double scale) {
    double dist = 0., along = 0.;
    for (int c = 0; c < d; ++c) {
        double u = (x[c * n + i] - point[c]) * scale - mean[c];
        along = __fma_rn(u, axis[c], along);
        dist = __fma_rn(u, u, dist);
    }
    return dist - along * along;
}
// Enclose the minimum transverse square at other cells between these
// endpoints, then compare each transverse square with that minimum.
// A count of -1 in the first slot denotes a missing slice.
extern "C" __global__ void volumes(const double *x, const int *ids, const int *window, const double *point,
                                   const double *peak, const double4 *info, const double *axis,
                                   const double *direction, const double *pos, const long long *order,
                                   const int *chosen, const double2 *edge, const double *center, int *bad,
                                   int2 *out, int n, int d, int k, int levels, double same) {
    int s = blockIdx.x, r = s / levels, inside = mass(s % levels, k), t = threadIdx.x;
    int a = chosen[s];
    if (a < 0) {
        if (!t) out[s] = make_int2(-1, -1);
        return;
    }
    const double4 f = info[r];
    axis += r * d;
    direction += r * d;
    point += r * d;
    peak += r * d;
    window += 6 * r;
    center += 2 * s * d;
    double left = edge[s].x, right = edge[s].y;
    double half = .5 * same * (right - left);
    double limit = __longlong_as_double(0x7ff0000000000000LL);
    if (inside)
        for (int j = window[2] + t; j < window[3]; j += Threads) {
            double w = pos[j];
            if (fabs(w - left) <= 2. * f.z || fabs(w - right) <= 2. * f.z) atomicExch(bad + r, 1);
            if (w > left && w < right)
                limit = fmin(limit, offset2(x, ids[j], n, d, point, center, axis, f.x));
        }
    __shared__ double best[Threads];
    best[t] = limit;
    __syncthreads();
    for (int b = Threads / 2; b; b /= 2) {
        if (t < b) best[t] = fmin(best[t], best[t + b]);
        __syncthreads();
    }
    limit = best[0] * same;
    double few = 0., many = 0.;
    for (int j = t; j < inside; j += Threads) {
        int i = ids[order[a + 1 + j]];
        double h = offset2(x, i, n, d, point, center, axis, f.x);
        if (!(fabs(h - limit) > 2. * f.w)) atomicExch(bad + r, 1);
        if (h < limit) few += 1.;
    }
    for (int j = window[4] + t; j < window[5]; j += Threads) {
        if (pos[j] <= half) {
            double h = offset2(x, ids[j], n, d, peak, center + d, direction, f.x);
            if (!(fabs(h - limit) > 2. * f.w)) atomicExch(bad + r, 1);
            if (h < limit) many += 1.;
        }
    }
    few = add_all(few);
    many = add_all(many);
    if (!t) out[s] = make_int2(int(few), int(many) - 1);
}
