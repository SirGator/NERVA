extern "C" __global__ void nerva_compact_continuous(
    const unsigned *offsets, const unsigned *edges, const unsigned *sources,
    const signed char *codes, const float *scales, const float *sensitivities,
    const float *inputs, const float *gates, const unsigned *external_offsets,
    const float *external, const float *coefficients, float *results,
    unsigned *counts, unsigned rows, unsigned activation, unsigned options
) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = -0.0f;
    unsigned count = 0;
    for (unsigned index = offsets[row]; index < offsets[row + 1]; ++index) {
        unsigned edge = edges[index];
        float gate = gates[edge];
        if (gate <= 0.0f) continue;
        float amplitude = (float)codes[edge] * scales[row] * fabsf(sensitivities[edge]);
        sum += gate * amplitude * inputs[4u * sources[edge]];
        ++count;
    }
    for (unsigned index = external_offsets[row]; index < external_offsets[row + 1]; ++index) {
        sum += external[index];
    }
    float *result = results + 5u * row;
    nerva_continuous_row(inputs, coefficients, result, row, rows, activation, options, sum);
    result[4] = sum;
    counts[row] = count;
}
