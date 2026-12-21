__device__ double nerva_dot(const float *a, const float *b, unsigned width) {
    double sum = 0.0;
    for (unsigned i = 0; i < width; ++i) sum += (double)a[i] * (double)b[i];
    return sum;
}

// The host launches whole warps. Every active warp owns one complete row.
__device__ double nerva_warp_sum(double value) {
    for (unsigned delta = 16; delta > 0; delta >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, delta);
    }
    return __shfl_sync(0xffffffff, value, 0);
}

__device__ double nerva_warp_max(double value) {
    for (unsigned delta = 16; delta > 0; delta >>= 1) {
        value = fmax(value, __shfl_down_sync(0xffffffff, value, delta));
    }
    return __shfl_sync(0xffffffff, value, 0);
}

__device__ unsigned nerva_ring_row(unsigned logical, unsigned oldest, unsigned rows) {
    unsigned tail = rows - oldest;
    return logical < tail ? oldest + logical : logical - tail;
}

__device__ double nerva_ring_score(
    const float *query, const float *keys, unsigned logical, unsigned rows,
    unsigned width, unsigned oldest, double scale, const float *bias, unsigned bias_len
) {
    unsigned physical = nerva_ring_row(logical, oldest, rows);
    double score = nerva_dot(query, keys + physical * width, width) * scale;
    if (bias_len != 0) score += (double)bias[min(rows - 1 - logical, bias_len - 1)];
    return score;
}

// A long single-query window can spread independent key scores across
// blocks while retaining the scalar dot-product order within each thread.
extern "C" __global__ void nerva_attention_ring_scores(
    const float *query, const float *keys, double *scores, unsigned rows,
    unsigned width, unsigned oldest, double scale, const float *bias, unsigned bias_len
) {
    unsigned logical = blockIdx.x * blockDim.x + threadIdx.x;
    if (logical >= rows) return;
    scores[logical] = nerva_ring_score(query, keys, logical, rows, width, oldest, scale, bias, bias_len);
}

__device__ bool nerva_rank_score(double score, unsigned index, double best, unsigned winner) {
    if (score != best) return score > best;
    if (score == 0.0 && signbit(score) != signbit(best)) return !signbit(score);
    return index < winner;
}

// One complete warp selects the highest logit, keeping the oldest logical
// row on a tie. Its softmax weight is one, so only that value is loaded.
extern "C" __global__ void nerva_attention_ring_top_one(
    const float *q, const float *k, const float *v, const double *scores, float *out,
    unsigned rows, unsigned width, unsigned value_width, unsigned oldest,
    double scale, const float *bias, unsigned bias_len, unsigned scores_ready
) {
    unsigned lane = threadIdx.x;
    unsigned winner = rows;
    double best = -1.7976931348623157e308;
    for (unsigned long long i = lane; i < rows; i += 32) {
        unsigned logical = (unsigned)i;
        double score = scores_ready ? scores[logical] :
            nerva_ring_score(q, k, logical, rows, width, oldest, scale, bias, bias_len);
        if (nerva_rank_score(score, logical, best, winner)) {
            best = score;
            winner = logical;
        }
    }
    for (unsigned delta = 16; delta > 0; delta >>= 1) {
        double score = __shfl_down_sync(0xffffffff, best, delta);
        unsigned logical = __shfl_down_sync(0xffffffff, winner, delta);
        if (nerva_rank_score(score, logical, best, winner)) {
            best = score;
            winner = logical;
        }
    }
    winner = __shfl_sync(0xffffffff, winner, 0);
    unsigned start = nerva_ring_row(winner, oldest, rows) * value_width;
    for (unsigned long long i = lane; i < value_width; i += 32) out[i] = v[start + i];
}

// The score buffer is scratch space: selected logits are removed in place.
extern "C" __global__ void nerva_attention_ring_top_k(
    const float *values, double *scores, float *out, unsigned rows,
    unsigned value_width, unsigned oldest, unsigned count
) {
    unsigned lane = threadIdx.x;
    __shared__ unsigned selected[32];
    __shared__ double weights[32];
    double maximum = 0.0;
    for (unsigned rank = 0; rank < count; ++rank) {
        unsigned winner = rows;
        double best = -1.7976931348623157e308;
        for (unsigned long long i = lane; i < rows; i += 32) {
            double score = scores[i];
            if (nerva_rank_score(score, (unsigned)i, best, winner)) {
                best = score;
                winner = (unsigned)i;
            }
        }
        for (unsigned delta = 16; delta > 0; delta >>= 1) {
            double score = __shfl_down_sync(0xffffffff, best, delta);
            unsigned logical = __shfl_down_sync(0xffffffff, winner, delta);
            if (nerva_rank_score(score, logical, best, winner)) {
                best = score;
                winner = logical;
            }
        }
        if (lane == 0) {
            if (rank == 0) maximum = best;
            scores[winner] = -1.7976931348623157e308;
            // Keep the accumulation in chronological order, as on the CPU.
            unsigned position = rank;
            while (position > 0 && selected[position - 1] > winner) {
                selected[position] = selected[position - 1];
                weights[position] = weights[position - 1];
                --position;
            }
            selected[position] = winner;
            weights[position] = exp(best - maximum);
        }
        __syncwarp();
    }
    double total = nerva_warp_sum(lane < count ? weights[lane] : 0.0);
    for (unsigned long long i = lane; i < value_width; i += 32) {
        double sum = 0.0;
        for (unsigned j = 0; j < count; ++j) {
            unsigned row = nerva_ring_row(selected[j], oldest, rows);
            sum += (weights[j] / total) * (double)values[row * value_width + i];
        }
        out[i] = (float)sum;
    }
}

// A block sorts up to 512 scores in parallel. Padding ranks below all
// valid scores, so non-power-of-two windows use the same sorting network.
extern "C" __global__ void nerva_attention_ring_top_k_sorted(
    const float *values, const double *scores, float *out, unsigned rows,
    unsigned value_width, unsigned oldest, unsigned count, unsigned padded, double mass_budget
) {
    unsigned lane = threadIdx.x;
    extern __shared__ double scratch[];
    double *logits = scratch;
    unsigned *indices = reinterpret_cast<unsigned *>(logits + padded);
    for (unsigned i = lane; i < padded; i += blockDim.x) {
        logits[i] = i < rows ? scores[i] : -1.7976931348623157e308;
        indices[i] = i;
    }
    __syncthreads();
    for (unsigned width = 2; width <= padded; width *= 2) {
        for (unsigned stride = width / 2; stride > 0; stride /= 2) {
            for (unsigned pair = lane; pair < padded / 2; pair += blockDim.x) {
                unsigned left = 2 * pair - (pair & (stride - 1));
                unsigned right = left + stride;
                bool descending = (left & width) == 0;
                bool right_first = nerva_rank_score(
                    logits[right], indices[right], logits[left], indices[left]
                );
                if (right_first == descending) {
                    double logit = logits[left];
                    unsigned index = indices[left];
                    logits[left] = logits[right];
                    indices[left] = indices[right];
                    logits[right] = logit;
                    indices[right] = index;
                }
            }
            __syncthreads();
        }
    }
    if (mass_budget >= 0.0) {
        __shared__ unsigned kept;
        __shared__ double retained_total;
        double maximum = logits[0];
        __syncthreads();
        for (unsigned i = lane; i < rows; i += blockDim.x) {
            logits[i] = exp(logits[i] - maximum);
        }
        __syncthreads();
        if (lane == 0) {
            double total = 0.0;
            for (unsigned i = 0; i < rows; ++i) total += logits[i];
            double limit = mass_budget * total;
            double omitted = 0.0;
            kept = rows;
            while (kept > 1 && omitted + logits[kept - 1] <= limit) {
                omitted += logits[--kept];
            }
            retained_total = total - omitted;
        }
        __syncthreads();
        for (unsigned i = lane; i < kept; i += blockDim.x) {
            logits[i] /= retained_total;
        }
        __syncthreads();
        for (unsigned long long i = lane; i < value_width; i += blockDim.x) {
            double sum = 0.0;
            for (unsigned j = 0; j < kept; ++j) {
                unsigned row = nerva_ring_row(indices[j], oldest, rows);
                sum += logits[j] * (double)values[row * value_width + i];
            }
            out[i] = (float)sum;
        }
        return;
    }
    if (lane >= 32) return;
    double weight = lane < count ? exp(logits[lane] - logits[0]) : 0.0;
    double total = nerva_warp_sum(weight);
    unsigned index = lane < count ? indices[lane] : rows;
    // Restore chronological order in one warp for value accumulation.
    for (unsigned width = 2; width <= 32; width *= 2) {
        for (unsigned stride = width / 2; stride > 0; stride /= 2) {
            unsigned other = __shfl_xor_sync(0xffffffff, index, stride);
            double other_weight = __shfl_xor_sync(0xffffffff, weight, stride);
            bool smaller = ((lane & width) == 0) == ((lane & stride) == 0);
            if ((smaller && other < index) || (!smaller && other > index)) {
                index = other;
                weight = other_weight;
            }
        }
    }
    __syncwarp();
    indices[lane] = index;
    logits[lane] = weight / total;
    __syncwarp();
    for (unsigned long long i = lane; i < value_width; i += 32) {
        double sum = 0.0;
        for (unsigned j = 0; j < count; ++j) {
            unsigned row = nerva_ring_row(indices[j], oldest, rows);
            sum += logits[j] * (double)values[row * value_width + i];
        }
        out[i] = (float)sum;
    }
}

extern "C" __global__ void nerva_attention(
    const float *q, const float *k, const float *v, double *prob, float *out,
    unsigned nq, unsigned nk, unsigned stride, unsigned d, unsigned dv, unsigned causal,
    unsigned offset, double scale, const float *bias, unsigned bias_len, unsigned oldest, unsigned scores_ready
) {
    unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    unsigned lane = threadIdx.x % 32;
    if (row >= nq) return;
    unsigned end = causal ? offset + row + 1 : nk;
    unsigned visible = min(end, stride);
    unsigned start = end - visible;
    double *p = prob + row * stride;
    double maximum = -1.7976931348623157e308;
    for (unsigned long long j = lane; j < visible; j += 32) {
        if (!scores_ready) {
            unsigned key_row = nerva_ring_row(start + (unsigned)j, oldest, nk);
            p[j] = nerva_dot(q + row * d, k + key_row * d, d) * scale;
            if (bias_len != 0) p[j] += (double)bias[min(visible - 1 - (unsigned)j, bias_len - 1)];
        }
        maximum = fmax(maximum, p[j]);
    }
    maximum = nerva_warp_max(maximum);
    double total = 0.0;
    for (unsigned long long j = lane; j < visible; j += 32) {
        p[j] = exp(p[j] - maximum);
        total += p[j];
    }
    total = nerva_warp_sum(total);
    for (unsigned long long j = lane; j < visible; j += 32) p[j] /= total;
    __syncwarp();
    for (unsigned long long i = lane; i < dv; i += 32) {
        double sum = 0.0;
        for (unsigned j = 0; j < visible; ++j) {
            unsigned key_row = nerva_ring_row(start + j, oldest, nk);
            sum += p[j] * (double)v[key_row * dv + i];
        }
        out[row * dv + i] = (float)sum;
    }
}

extern "C" __global__ void nerva_attention_query(
    const float *k, const float *v, const double *prob, const float *seed,
    double *score, float *dq, unsigned nq, unsigned nk, unsigned stride, unsigned d,
    unsigned dv, unsigned causal, unsigned offset, double scale
) {
    unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    unsigned lane = threadIdx.x % 32;
    if (row >= nq) return;
    unsigned end = causal ? offset + row + 1 : nk;
    unsigned visible = min(end, stride);
    unsigned start = end - visible;
    const double *p = prob + row * stride;
    double *ds = score + row * stride;
    double mean = 0.0;
    for (unsigned long long j = lane; j < visible; j += 32) {
        ds[j] = nerva_dot(seed + row * dv, v + (start + j) * dv, dv);
        mean += ds[j] * p[j];
    }
    mean = nerva_warp_sum(mean);
    for (unsigned long long j = lane; j < visible; j += 32) ds[j] = p[j] * (ds[j] - mean) * scale;
    __syncwarp();
    for (unsigned long long i = lane; i < d; i += 32) {
        double sum = 0.0;
        for (unsigned j = 0; j < visible; ++j) sum += ds[j] * (double)k[(start + j) * d + i];
        dq[row * d + i] = (float)sum;
    }
}

extern "C" __global__ void nerva_attention_key_value(
    const float *q, const double *prob, const double *score, const float *seed,
    float *dk, float *dv_grad, unsigned nq, unsigned nk, unsigned stride, unsigned d,
    unsigned dv, unsigned causal, unsigned offset
) {
    unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    unsigned lane = threadIdx.x % 32;
    if (row >= nk) return;
    unsigned first = causal && row > offset ? row - offset : 0;
    unsigned last = nq;
    if (causal) {
        // Use a wider sum before clipping to the query row count.
        unsigned long long absolute_end = (unsigned long long)row + stride;
        last = absolute_end > offset ? (unsigned)min(absolute_end - offset, (unsigned long long)nq) : 0;
    }
    for (unsigned long long i = lane; i < d; i += 32) {
        double sum = 0.0;
        for (unsigned t = first; t < last; ++t) {
            unsigned end = causal ? offset + t + 1 : nk;
            unsigned start = end - min(end, stride);
            sum += score[t * stride + (row - start)] * (double)q[t * d + i];
        }
        dk[row * d + i] = (float)sum;
    }
    for (unsigned long long i = lane; i < dv; i += 32) {
        double sum = 0.0;
        for (unsigned t = first; t < last; ++t) {
            unsigned end = causal ? offset + t + 1 : nk;
            unsigned start = end - min(end, stride);
            sum += prob[t * stride + (row - start)] * (double)seed[t * dv + i];
        }
        dv_grad[row * dv + i] = (float)sum;
    }
}

extern "C" __global__ void nerva_attention_bias(
    const double *score, float *grad, unsigned nq, unsigned stride, unsigned offset,
    double scale, unsigned bias_len
) {
    unsigned bin = blockIdx.x * blockDim.x + threadIdx.x;
    if (bin >= bias_len) return;
    double sum = 0.0;
    for (unsigned row = 0; row < nq; ++row) {
        unsigned visible = min(offset + row + 1, stride);
        if (bin >= visible) continue;
        unsigned newest = visible - 1 - bin;
        unsigned oldest = bin == bias_len - 1 ? 0 : newest;
        for (unsigned key = oldest; key <= newest; ++key) sum += score[row * stride + key];
    }
    grad[bin] = (float)(sum / scale);
}
