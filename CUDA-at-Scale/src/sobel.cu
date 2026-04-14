#include <cuda_runtime.h>
#include <cmath>
#include "sobel.h"

__global__ void sobelKernel(
    unsigned char* input,
    unsigned char* output,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x > 0 && x < width - 1 && y > 0 && y < height - 1) {
        int gx =
            -input[(y-1)*width + (x-1)] - 2*input[y*width + (x-1)] - input[(y+1)*width + (x-1)] +
             input[(y-1)*width + (x+1)] + 2*input[y*width + (x+1)] + input[(y+1)*width + (x+1)];

        int gy =
            -input[(y-1)*width + (x-1)] - 2*input[(y-1)*width + x] - input[(y-1)*width + (x+1)] +
             input[(y+1)*width + (x-1)] + 2*input[(y+1)*width + x] + input[(y+1)*width + (x+1)];

        int magnitude = min(255, abs(gx) + abs(gy));
        output[y * width + x] = magnitude;
    }
}

void launchSobelKernel(
    unsigned char* d_input,
    unsigned char* d_output,
    int width,
    int height
) {
    dim3 block(16, 16);
    dim3 grid(
        (width + block.x - 1) / block.x,
        (height + block.y - 1) / block.y
    );

    sobelKernel<<<grid, block>>>(d_input, d_output, width, height);
}
