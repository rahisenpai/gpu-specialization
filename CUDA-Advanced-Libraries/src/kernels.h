#pragma once

// Launches a CUDA kernel that applies a moving average filter
// input  : device pointer to input signal
// output : device pointer to filtered signal
// n      : number of samples
// window : half window size (total window = 2*window + 1)
void launchMovingAverageKernel(
    const float* d_input,
    float* d_output,
    int n,
    int window
);

// Launches a CUDA kernel that computes the discrete derivative
// input  : device pointer to input signal
// output : device pointer to derivative signal
// n      : number of samples
void launchDerivativeKernel(
    const float* d_input,
    float* d_output,
    int n
);
