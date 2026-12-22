// Inputs per row: previous activity, previous slow state, input, noise sample.
// Optional bias, memory and slow retention offsets follow the rows in that order.
// The standalone transition kernel receives its nine coefficients after the offsets.
// Outputs per row: pre-activation, activity, slow state, gate score.
__device__ float nerva_sigmoid(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

__device__ void nerva_continuous_row(
    const float *rows, const float *p, float *results,
    unsigned row, unsigned count, unsigned activation, unsigned options, float input
) {
    const unsigned index = row * 4;
    const float previous = rows[index];
    const float previous_slow = rows[index + 1];
    const float bias = (options & 8u) ? p[1] + rows[4u * count + row] : p[1];
    const unsigned memory_start = ((options & 8u) ? 5u : 4u) * count;
    const float memory = (options & 16u) ? p[0] + rows[memory_start + row] : p[0];
    float pre_activation = memory * previous + input + bias;
    if (options & 1u) pre_activation += p[2] * rows[index + 3];

    float slow = 0.0f;
    if (options & 2u) {
        const unsigned slow_start = memory_start + ((options & 16u) ? count : 0u);
        const float retention = (options & 32u) ? p[3] + rows[slow_start + row] : p[3];
        slow = retention * previous_slow + p[4] * input;
        pre_activation += p[5] * slow;
    }

    float candidate = pre_activation;
    if (activation == 1u) candidate = tanhf(pre_activation);
    if (activation == 2u) candidate = fmaxf(pre_activation, 0.0f);
    if (activation == 3u) candidate = pre_activation * nerva_sigmoid(pre_activation);

    float gate_score = 0.0f;
    if (options & 4u) {
        gate_score = p[6] * previous + p[7] * input + p[8];
        const float update = nerva_sigmoid(gate_score);
        candidate = (1.0f - update) * previous + update * candidate;
    }
    results[0] = pre_activation;
    results[1] = candidate;
    results[2] = slow;
    results[3] = gate_score;
}

extern "C" __global__ void nerva_continuous(
    const float *rows, float *results,
    unsigned count, unsigned activation, unsigned options
) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count) return;
    const unsigned input_width = 4u + ((options & 8u) != 0u) + ((options & 16u) != 0u)
        + ((options & 32u) != 0u);
    const float *p = rows + input_width * count;
    nerva_continuous_row(rows, p, results + row * 4, row, count, activation, options, rows[row * 4 + 2]);
}
