#include <cuda_runtime.h>
#include "kernels.h"

// -------------------------------
// Moving Average Kernel
// -------------------------------
__global__ void movingAverageKernel(
    const float* input,
    float* output,
    int n,
    int window
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float sum = 0.0f;
    int count = 0;

    int start = idx - window;
    int end   = idx + window;

    if (start < 0) start = 0;
    if (end >= n) end = n - 1;

    for (int i = start; i <= end; i++) {
        sum += input[i];
        count++;
    }

    output[idx] = sum / count;
}

// -------------------------------
// Discrete Derivative Kernel
// -------------------------------
__global__ void derivativeKernel(
    const float* input,
    float* output,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n - 1) return;

    output[idx] = input[idx + 1] - input[idx];
}

// -------------------------------
// Kernel Launch Wrappers
// -------------------------------
void launchMovingAverageKernel(
    const float* d_input,
    float* d_output,
    int n,
    int window
) {
    const int blockSize = 256;
    const int gridSize = (n + blockSize - 1) / blockSize;

    movingAverageKernel<<<gridSize, blockSize>>>(
        d_input,
        d_output,
        n,
        window
    );
}

void launchDerivativeKernel(
    const float* d_input,
    float* d_output,
    int n
) {
    const int blockSize = 256;
    const int gridSize = (n + blockSize - 1) / blockSize;

    derivativeKernel<<<gridSize, blockSize>>>(
        d_input,
        d_output,
        n
    );
}
