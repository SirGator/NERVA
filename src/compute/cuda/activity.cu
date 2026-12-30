// Continuous tanh dynamics with source-triggered gated trace updates.
// Dimensions and layouts are validated in activity.rs. B is a set of
// independent recordings, each starting from rest. A group owns a row,
// a single lane owns an edge. Only the leading lane writes row state.
namespace nv_activity {
using Index = unsigned long long;
constexpr unsigned none = ~0u;
struct Shape {
    unsigned n, m, batch, period, events, width, stride;
    __device__ Shape(const unsigned *d)
        : n(d[0]), m(d[1]), batch(d[2]), period(d[3]), events(d[4]), width(d[5]), stride(d[6]) {}
    __device__ Index row(unsigned t, unsigned r) const { return Index(t) * batch * n + r; }
    __device__ Index edge(unsigned t, unsigned k) const {
        // Keep checkpoints and one replay block. An incomplete final block
        // is still resident at the start of the reverse pass.
        unsigned rem = t % stride;
        unsigned slot = rem ? (events * period) / stride + rem : t / stride;
        return Index(slot) * batch * m + k;
    }
};
__device__ float logistic(float x) { return 1.0f / (1.0f + expf(-x)); }
// The cell biases and memory coefficients follow twelve shared values.
constexpr unsigned cells = 12;
// Following the two cell rows, each enabled branch adds three shared
// parameters. No slow values are read or written on single-state graphs.
constexpr unsigned gated = 1, slow_state = 2;
__device__ const float *slow_params(const float *p, const Shape &d, unsigned flags) {
    return p + cells + 2*d.n + ((flags & gated) ? 3 : 0);
}
__device__ float delivery(const float *p, float x) {
    const float gate = logistic(p[9] + p[10] * x);
    return gate < p[11] ? 0.f : gate;
}
__device__ float gain(const float *p, float e, float z) {
    return logistic(p[5] + p[6]*fabsf(e) + p[7]*fabsf(z) + p[8]*e*z);
}
__device__ float slope_abs(float v) { return v == 0.f ? 0.f : copysignf(1.f, v); }
// blockDim.x is a power of two from 1 to 32. Adjacent groups may have
// different row lengths and diverge, so never use a full-warp mask here.
// In particular, a partial last chunk must still enter the shuffles with
// every lane. The original, left-to-right FP32 addition order matters for
// release detection and for subsequent learning.
__device__ unsigned row_id() { return blockIdx.x * blockDim.y + threadIdx.y; }
// Specialize the serial reference and common group sizes at the kernel
// boundary, so short serial rows do not pay for a branch at every edge.
// Interleaved tapes store all samples of an edge or neuron side by side.
// shift is log2(batch) on those tapes and zero on ordinary recordings.
// The live stream always uses ordinary sample order.
template <unsigned N, bool Interleave = false> struct Group {
    const unsigned shift = 0;
    __device__ unsigned cell(unsigned r, unsigned n) const {
        return Interleave ? r >> shift : r % n;
    }
    __device__ unsigned sample(unsigned r, unsigned n) const {
        return Interleave ? r & ((1u << shift) - 1) : r / n;
    }
    __device__ unsigned local(unsigned k) const { return Interleave ? k << shift : k; }
    __device__ unsigned slot(unsigned b, unsigned m, unsigned k) const {
        return Interleave ? (k << shift) + b : b*m + k;
    }
    const unsigned width = N ? N : blockDim.x;
    const unsigned lane = N == 1 ? 0u : threadIdx.x;
    __device__ float gather(float acc, float term, unsigned remaining) const {
        if (N == 1) return acc + term;
        const unsigned mask = (0xffffffffu >> (32 - width)) << ((threadIdx.y * width) & 31);
        for (unsigned l=0; l<width; ++l) {
            if (l < remaining) acc += __shfl_sync(mask, term, l, width);
        }
        return acc;
    }
};
template <class F> __device__ void by_width(F operation) {
    switch (blockDim.x) {
        case 1: operation(Group<1>{}); break;
        case 8: operation(Group<8>{}); break;
        case 16: operation(Group<16>{}); break;
        default: operation(Group<0>{}); break;
    }
}
template <class F> __device__ void tape_rows(unsigned shift, F operation) {
    if (shift == 3) operation(Group<8,true>{3});
    else if (shift == 4) operation(Group<4,true>{4});
    else if (shift) operation(Group<1,true>{shift});
    else by_width(operation);
}
// The gate sees the aggregated synaptic and external current before bias,
// as in ContinuousParams::forward. Its three coefficients follow both rows.
__device__ float update_fraction(const float *gate, float previous, float input) {
    return logistic(gate[0]*previous + gate[1]*input + gate[2]);
}
template <class G> __device__ float integrate(G g,
    Shape d, const float *p, const unsigned *offset, const unsigned *incoming,
    const unsigned *src, const float *amp, const float *prev, const float *trace,
    unsigned j, unsigned input
) {
    float sum = -0.f;
    const unsigned end = offset[j+1];
    for (unsigned q=offset[j]; q<end; q+=g.width) {
        float term = 0.f;
        if (q+g.lane < end) {
            const unsigned k = incoming[q+g.lane];
            const float x = prev[g.local(src[k])];
            const float w = delivery(p, x) * amp[k];
            term = w * (1.f + trace[g.local(k)]) * x;
        }
        sum = g.gather(sum, term, end-q);
    }
    if (input == j) sum += p[0];
    return sum;
}
// Only the owning lane reads and updates its second state. This is safe
// for an in-place stream update even with several lanes per target.
__device__ float activate(Shape d, const float *p, unsigned flags, unsigned j,
    float prev, float sum, const float *slow_in, float *slow_out, unsigned r
) {
    float z = p[cells+d.n+j] * prev + sum + p[cells+j];
    if (flags & slow_state) {
        const float *v = slow_params(p,d,flags);
        const float s = v[0] * slow_in[r] + v[1] * sum;
        slow_out[r] = s;
        z += v[2] * s;
    }
    const float candidate = tanhf(z);
    if (!(flags & gated)) return candidate;
    const float u = update_fraction(p+cells+2*d.n, prev, sum);
    return (1.f-u)*prev + u*candidate;
}
__device__ bool detect(const float *p, float &peak, unsigned &armed, float change) {
    peak = fmaxf(change, peak * p[1]);
    const bool release = armed && change <= p[3] * peak;
    if (release) armed = 0;
    else if (change > p[2] && change == peak) armed = 1;
    return release;
}
__device__ float update(const float *p, float s, float sign, float a, float y) {
    const float z = s / (0.001f + fabsf(s));
    const float raw = gain(p, sign*a*y, z) * (0.225f*sign*a*y);
    return fminf(0.9f, fmaxf(-0.9f, s + raw*p[4]));
}
}

extern "C" __global__ void nerva_activity_cells(
    const unsigned *dims, const float *p, const unsigned *offset, const unsigned *incoming,
    const unsigned *src, const float *amp, const unsigned *input, const unsigned *port,
    const float *trace, float *h, unsigned *origin, unsigned *last,
    float *peak, unsigned *armed, float *readout, unsigned flags, float *currents, float *slow, unsigned t, unsigned shift
) {
    using namespace nv_activity;
    const Shape d(dims);
    const unsigned lane = row_id();
    if (lane >= d.n * d.batch) return;
    tape_rows(shift, [&](auto g) {
        const unsigned j = g.cell(lane,d.n), b = g.sample(lane,d.n), r = b*d.n+j;
        const unsigned event = b * d.events + (t - 1) / d.period;
        const float old = h[d.row(t-1, lane)];
        const float sum = integrate(g, d, p, offset, incoming, src, amp, h+d.row(t-1, g.slot(b,d.n,0)),
            trace+d.edge(t-1, g.slot(b,d.m,0)), j, input[event]);
        if (g.lane) return;
        const float *slow_in = (flags & slow_state) ? slow+d.row(t-1,0) : nullptr;
        float *slow_out = (flags & slow_state) ? slow+d.row(t,0) : nullptr;
        const float y = activate(d,p,flags,j,old,sum,slow_in,slow_out,r);
        if (flags) currents[d.row(t,r)] = sum;
        h[d.row(t,lane)] = y;
        const bool release = detect(p, peak[r], armed[r], fabsf(y - old));
        origin[d.row(t,lane)] = release ? last[r] : none;
        if (release) last[r] = t;
        if (!(t % d.period) && port[j] != none)
            readout[Index(event)*d.width + port[j]] = y;
    });
}

// Exactly the same update is used when replaying the interior of a block.
extern "C" __global__ void nerva_activity_writes(
    const unsigned *dims, const float *p, const unsigned *src, const unsigned *dst,
    const float *sign, const float *h, const unsigned *origin, float *trace,
    unsigned first, unsigned end, unsigned shift
) {
    using namespace nv_activity;
    const Shape d(dims);
    const unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= d.m*d.batch) return;
    const unsigned k = shift ? e >> shift : e % d.m;
    const unsigned base = shift ? e & (d.batch - 1) : (e / d.m)*d.n;
    const unsigned stride = shift ? d.batch : 1;
    const unsigned i = base+stride*src[k], j = base+stride*dst[k];
    float s = trace[d.edge(first-1, e)];
    for (unsigned t=first; t<end; ++t) {
        const unsigned from = origin[d.row(t,i)];
        if (from != none) {
            const float a = h[d.row(from,i)], y = h[d.row(t,j)];
            s = update(p, s, sign[k], a, y);
        }
        trace[d.edge(t,e)] = s;
    }
}

// A single owner visits all transitions of each edge in sample order.
// The activity recorder accepts only signed, unattenuated FP32 amplitudes.
// Use the fixed magnitude and soft source gate, without the temporary trace.
extern "C" __global__ void nerva_activity_oja(
    const unsigned *dims, const float *p, const unsigned *src, const unsigned *dst,
    const float *amp, const float *sign, const float *h, const unsigned *periods, double *sums, unsigned shift
) {
    using namespace nv_activity;
    const Shape d(dims);
    const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= d.m) return;
    const double weight = fabsf(amp[k]), sensitivity = sign[k];
    double total = 0.0;
    for (unsigned b=0; b<d.batch; ++b) {
        const unsigned i = shift ? d.batch*src[k]+b : b*d.n + src[k];
        const unsigned j = shift ? d.batch*dst[k]+b : b*d.n + dst[k];
        for (unsigned t=0; t<periods[b]*d.period; ++t) {
            const float x = h[d.row(t,i)];
            const double gate = delivery(p, x), y = h[d.row(t+1,j)];
            total += gate*y*(sensitivity*x - weight*y);
        }
    }
    sums[k] = total;
}

// Each edge has its samples in one contiguous run on interleaved tapes.
// Reduce from positive zero in the original sample order. In particular,
// a warp tree or an atomic accumulation could change the training history.
extern "C" __global__ void nerva_activity_weight_sums(
    const unsigned *dims, const unsigned *ends, unsigned groups,
    const float *dw, float *sums
) {
    using namespace nv_activity;
    const Shape d(dims);
    const unsigned k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= d.m) return;
    unsigned sample = 0;
    for (unsigned g=0; g<groups; ++g) {
        float total = 0.f;
        for (; sample<ends[g]; ++sample) total += dw[k*d.batch + sample];
        sums[g*d.m+k] = total;
    }
}

// Seeds start in an otherwise empty adjoint tape. A release can point
// to a much earlier port observation, whose seed must already be present.
extern "C" __global__ void nerva_activity_seeds(
    const unsigned *dims, const unsigned *port, const float *seeds, float *adj, unsigned shift
) {
    using namespace nv_activity;
    const Shape d(dims);
    const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= d.n*d.batch || port[r % d.n] == none) return;
    // The adjoint stays private to the reverse pass. Its row is the
    // owning thread index in both layouts, even at the initial seeds.
    const unsigned lane = shift ? (r % d.n)*d.batch + r / d.n : r;
    for (unsigned g=0; g<d.events; ++g)
        adj[d.row((g+1)*d.period,lane)] = seeds[(Index(r / d.n)*d.events+g)*d.width + port[r % d.n]];
}

// Reverse the local trace write. Release decisions are held fixed.
extern "C" __global__ void nerva_activity_reverse_write(
    const unsigned *dims, const float *p, const unsigned *src, const unsigned *dst,
    const float *sign, const float *h, const unsigned *origin, const float *trace,
    float *ds, float *pair, unsigned t, unsigned shift
) {
    using namespace nv_activity;
    const Shape d(dims);
    const unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= d.m*d.batch) return;
    const unsigned k = shift ? e >> shift : e % d.m;
    const unsigned base = shift ? e & (d.batch - 1) : (e / d.m)*d.n;
    const unsigned stride = shift ? d.batch : 1;
    const unsigned i = base+stride*src[k], j = base+stride*dst[k], from = origin[d.row(t,i)];
    pair[e] = 0.f;
    if (from == none || ds[e] == 0.f) return;
    if (fabsf(trace[d.edge(t,e)]) >= 0.9f) {
        ds[e] = 0.f;
        return;
    }
    const float s = trace[d.edge(t-1,e)], denom = 0.001f + fabsf(s), z = s/denom;
    const float evidence = sign[k] * h[d.row(from,i)] * h[d.row(t,j)];
    const float g = gain(p, evidence, z);
    const float scale = p[4]*0.225f, slope = scale*evidence*g*(1.f-g);
    const float de = scale*g + slope*(p[6]*slope_abs(evidence) + p[8]*z);
    pair[e] = ds[e]*de*sign[k];
    ds[e] *= 1.f + slope*(p[7]*slope_abs(z) + p[8]*evidence)*0.001f/(denom*denom);
}

extern "C" __global__ void nerva_activity_reverse_cell(
    const unsigned *dims, const unsigned *offset, const unsigned *incoming, const unsigned *src,
    const float *h, const unsigned *origin, const float *pair,
    float *adj, float *db, float *dm, const float *p, unsigned flags,
    float *currents, float *dg, const float *slow, float *dslow, float *dparams, unsigned t, unsigned shift
) {
    using namespace nv_activity;
    const Shape d(dims);
    const unsigned lane = row_id();
    if (lane >= d.n*d.batch) return;
    tape_rows(shift, [&](auto g) {
        const unsigned j = g.cell(lane,d.n), b = g.sample(lane,d.n), r = b*d.n+j;
        float dy = g.lane ? 0.f : adj[d.row(t,lane)];
        const unsigned end = offset[j+1];
        for (unsigned q=offset[j]; q<end; q+=g.width) {
            // Adding negative zero preserves the sign of a zero accumulator.
            // Inactive pairs have no valid origin, so skip the state read.
            float term = -0.f;
            if (q+g.lane < end) {
                const unsigned k = incoming[q+g.lane];
                const float value = pair[g.slot(b,d.m,k)];
                if (value != 0.f) {
                    const unsigned i = g.slot(b,d.n,src[k]), from = origin[d.row(t,i)];
                    term = value * h[d.row(from,i)];
                }
            }
            dy = g.gather(dy, term, end-q);
        }
        if (g.lane) return;
        const float prev = h[d.row(t-1,lane)];
        if (flags) {
            const float *gate = p+cells+2*d.n;
            const float sum = currents[d.row(t,r)], memory = p[cells+d.n+j];
            float z = memory*prev + sum + p[cells+j];
            if (flags & slow_state) z += slow_params(p,d,flags)[2]*slow[d.row(t,r)];
            const float y = tanhf(z);
            const float u = (flags & gated) ? update_fraction(gate, prev, sum) : 1.f;
            const float dz = dy*u*(1.f-y*y);
            float input = dz, carry = dz*memory + dy*(1.f-u);
            if (flags & gated) {
                const float score = dy*(y-prev)*u*(1.f-u);
                input += score*gate[1];
                carry += score*gate[0];
                dg[3*Index(r)] += score*prev;
                dg[3*Index(r)+1] += score*sum;
                dg[3*Index(r)+2] += score;
            }
            if (flags & slow_state) {
                const float *v = slow_params(p,d,flags);
                const float w = dslow[r] + dz*v[2];
                dslow[r] = w*v[0];
                input += w*v[1];
                dparams[3*Index(r)] += w*slow[d.row(t-1,r)];
                dparams[3*Index(r)+1] += w*sum;
                dparams[3*Index(r)+2] += dz*slow[d.row(t,r)];
            }
            adj[d.row(t,lane)] = input;
            // Reuse the consumed current row for the recurrent derivative.
            // reverse_source adds it after deferred trace-release gradients.
            currents[d.row(t,r)] = carry;
            db[r] += dz;
            dm[r] += dz*prev;
        } else {
            const float y = h[d.row(t,lane)];
            dy *= 1.f - y*y;
            adj[d.row(t,lane)] = dy;
            db[r] += dy;
            dm[r] += dy*prev;
        }
    });
}

extern "C" __global__ void nerva_activity_reverse_source(
    const unsigned *dims, const float *p, const unsigned *offset, const unsigned *outgoing,
    const unsigned *dst, const float *amp, const float *sign, const float *h,
    const unsigned *origin, const float *trace, const float *pair,
    float *adj, float *ds, float *dw, unsigned flags, const float *currents, unsigned t, unsigned shift
) {
    using namespace nv_activity;
    const Shape d(dims);
    const unsigned lane = row_id();
    if (lane >= d.n*d.batch) return;
    tape_rows(shift, [&](auto g) {
        const unsigned i = g.cell(lane,d.n), b = g.sample(lane,d.n), r = b*d.n+i;
        const unsigned from = origin[d.row(t,lane)];
        const unsigned end = offset[i+1];
        if (from != none) {
            float prior = g.lane ? 0.f : adj[d.row(from,lane)];
            for (unsigned q=offset[i]; q<end; q+=g.width) {
                float term = 0.f;
                if (q+g.lane < end) {
                    const unsigned k = outgoing[q+g.lane];
                    term = pair[g.slot(b,d.m,k)]*h[d.row(t,g.slot(b,d.n,dst[k]))];
                }
                prior = g.gather(prior, term, end-q);
            }
            if (!g.lane) adj[d.row(from,lane)] = prior;
        }
        const float x = h[d.row(t-1,lane)], gate = delivery(p, x);
        // The leader owns both reads and writes even when from equals t-1.
        const float carry = flags ? currents[d.row(t,r)] : p[cells+d.n+i]*adj[d.row(t,lane)];
        float dx = g.lane ? 0.f : adj[d.row(t-1,lane)] + carry;
        for (unsigned q=offset[i]; q<end; q+=g.width) {
            float term = 0.f;
            if (q+g.lane < end) {
                const unsigned k = outgoing[q+g.lane], e = g.slot(b,d.m,k);
                // On an excluded branch the delivered signal and its
                // derivatives are zero. Local trace updates stay independent.
                const float delta = adj[d.row(t,g.slot(b,d.n,dst[k]))] * gate;
                const float z = 1.f + trace[d.edge(t-1,e)];
                dw[e] += delta*sign[k]*z*x;
                ds[e] += delta*amp[k]*x;
                term = delta*amp[k]*z*(1.f+p[10]*x*(1.f-gate));
            }
            dx = g.gather(dx, term, end-q);
        }
        if (!g.lane) adj[d.row(t-1,lane)] = dx;
    });
}

// A live stream reuses two state rows and one trace vector. Store the
// source value at the last release instead of indexing earlier states.
extern "C" __global__ void nerva_activity_stream_cells(
    const unsigned *dims, const float *p, const unsigned *offset, const unsigned *incoming,
    const unsigned *src, const float *amp, const unsigned *port,
    const float *trace, const float *prev, float *next, float *held, float *released,
    float *peak, unsigned *armed, float *readout, unsigned input,
    const unsigned *drives, unsigned flags, unsigned event
) {
    using namespace nv_activity;
    const Shape d(dims);
    const unsigned r = row_id();
    if (r >= d.n*d.batch) return;
    const unsigned b = d.batch == 1 ? 0u : r/d.n, j = r - b*d.n;
    const unsigned at = event == none ? 0u : b*d.events + event;
    if (event != none) input = drives[at];
    by_width([&](auto g) {
        const float sum = integrate(g, d, p, offset, incoming, src, amp,
                                    prev+b*d.n, trace+b*d.m, j, input);
        if (g.lane) return;
        float *slow = (flags & slow_state) ? peak + d.batch*d.n : nullptr;
        const float y = activate(d,p,flags,j,prev[r],sum,slow,slow,r);
        next[r] = y;
        const bool release = detect(p, peak[r], armed[r], fabsf(y - prev[r]));
        released[r] = release ? held[r] : 0.f;
        if (release) held[r] = y;
        if (port[j] != none) readout[Index(at)*d.width + port[j]] = y;
    });
}

// A diagnostic intervention at a tick boundary of one live trajectory.
// The release detector and held presynaptic sample belong to the recipient.
// Readout is a view of current cells and must change without another tick.
extern "C" __global__ void nerva_activity_stream_transfer(
    unsigned n, unsigned flags, const unsigned *port, const unsigned char *take,
    const float *source, const float *source_peak, float *current, float *peak, float *readout
) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n || !take[j]) return;
    current[j] = source[j];
    if (flags & nv_activity::slow_state) peak[n+j] = source_peak[n+j];
    if (port[j] != nv_activity::none) readout[port[j]] = source[j];
}

extern "C" __global__ void nerva_activity_stream_writes(
    const unsigned *dims, const float *p, const unsigned *src, const unsigned *dst,
    const float *sign, const float *next, const float *released, float *trace
) {
    const unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= dims[1]*dims[2]) return;
    const unsigned b = dims[2] == 1 ? 0u : e/dims[1], k = e-b*dims[1], base = b*dims[0];
    const float a = released[base+src[k]];
    if (a != 0.f)
        trace[e] = nv_activity::update(p, trace[e], sign[k], a, next[base+dst[k]]);
}
