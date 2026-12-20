__device__ double nerva_normalized(float value, double mean, double inverse) {
    return ((double)value - mean) * inverse;
}

// One thread per row, keeping the reference reduction order.
extern "C" __global__ void nerva_normalize(
    const float *input, const float *scale, const float *bias, const float *seed,
    float *output, double *stats, unsigned rows, unsigned width,
    float epsilon, unsigned centered, unsigned has_bias, unsigned backward
) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    unsigned start = row * width;
    double mean = 0.0;
    if (centered) {
        for (unsigned i = 0; i < width; ++i) mean += (double)input[start + i];
        mean /= (double)width;
    }
    double squares = 0.0;
    for (unsigned i = 0; i < width; ++i) {
        double value = (double)input[start + i] - mean;
        squares += value * value;
    }
    double inverse = 1.0 / sqrt(squares / (double)width + (double)epsilon);
    if (!backward) {
        for (unsigned i = 0; i < width; ++i) {
            double value = nerva_normalized(input[start + i], mean, inverse);
            output[start + i] = (float)(value * (double)scale[i] + (has_bias ? (double)bias[i] : 0.0));
        }
        return;
    }

    stats[2 * row] = mean;
    stats[2 * row + 1] = inverse;
    double center = 0.0, projection = 0.0;
    for (unsigned i = 0; i < width; ++i) {
        double scaled = (double)seed[start + i] * (double)scale[i];
        center += scaled;
        projection += scaled * nerva_normalized(input[start + i], mean, inverse);
    }
    center = centered ? center / (double)width : 0.0;
    projection /= (double)width;
    for (unsigned i = 0; i < width; ++i) {
        double scaled = (double)seed[start + i] * (double)scale[i];
        double value = nerva_normalized(input[start + i], mean, inverse);
        output[start + i] = (float)(inverse * (scaled - center - value * projection));
    }
}

// One thread per feature sums gradients across rows without atomics.
extern "C" __global__ void nerva_normalize_affine(
    const float *input, const float *seed, const double *stats,
    float *gain, float *bias, unsigned rows, unsigned width, unsigned has_bias
) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    double dg = 0.0, db = 0.0;
    for (unsigned row = 0; row < rows; ++row) {
        unsigned index = row * width + i;
        double derivative = (double)seed[index];
        dg += derivative * nerva_normalized(input[index], stats[2 * row], stats[2 * row + 1]);
        db += derivative;
    }
    gain[i] = (float)dg;
    if (has_bias) bias[i] = (float)db;
}
