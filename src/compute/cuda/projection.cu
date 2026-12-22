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
        sum += weights[feature * columns + column] * output_seed[lane * columns + column];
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
