extern "C" __global__ void nerva_project_rows(
    const float *weights, const float *bias, const float *input, float *output,
    unsigned width, unsigned columns, unsigned count
) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    unsigned lane = index / columns;
    unsigned column = index % columns;
    float sum = 0.0f;
    for (unsigned feature = 0; feature < width; ++feature) {
        sum += weights[feature * columns + column] * input[lane * width + feature];
    }
    output[index] = bias[column] + sum;
}

extern "C" __global__ void nerva_projection_input_gradients(
    const float *weights, const float *output_seed, float *input_seed,
    unsigned width, unsigned columns, unsigned count
) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    unsigned lane = index / width;
    unsigned feature = index % width;
    float sum = 0.0f;
    for (unsigned column = 0; column < columns; ++column) {
        sum += weights[column * width + feature] * output_seed[lane * columns + column];
    }
    input_seed[index] = sum;
}

extern "C" __global__ void nerva_projection_weight_gradients(
    const float *input, const float *seed, const unsigned *slots, float *gradient,
    unsigned width, unsigned columns, unsigned count
) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    unsigned matrix_size = width * columns;
    unsigned lane = index / matrix_size;
    unsigned weight = index % matrix_size;
    unsigned column = weight / width;
    unsigned feature = weight % width;
    gradient[slots[lane] * matrix_size + weight] +=
        seed[lane * columns + column] * input[lane * width + feature];
}

extern "C" __global__ void nerva_projection_weight_gradients_in_order(
    const float *input, const float *seed, float *gradient,
    unsigned width, unsigned columns, unsigned rows, unsigned slot, unsigned matrix_size
) {
    unsigned weight = blockIdx.x * blockDim.x + threadIdx.x;
    if (weight >= matrix_size) return;
    unsigned column = weight / width;
    unsigned feature = weight % width;
    unsigned offset = slot * matrix_size + weight;
    float sum = gradient[offset];
    for (unsigned row = 0; row < rows; ++row) {
        // Match consecutive one-row accumulations, including their rounding order.
        sum = __fadd_rn(sum, __fmul_rn(seed[row * columns + column], input[row * width + feature]));
    }
    gradient[offset] = sum;
}
