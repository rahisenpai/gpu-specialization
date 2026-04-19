#include <cuda_runtime.h>
#include <vector>
#include <cmath>
#include <fstream>
#include <iostream>
#include <chrono>

#include "kernels.h"

// ------------------------------------
// Utility: write CSV
// ------------------------------------
void writeCSV(const std::string& filename, const std::vector<float>& data) {
    std::ofstream file(filename);
    for (float v : data) {
        file << v << "\n";
    }
    file.close();
}

// ------------------------------------
// CPU Implementations
// ------------------------------------
void cpuMovingAverage(
    const std::vector<float>& input,
    std::vector<float>& output,
    int window
) {
    int n = input.size();
    for (int i = 0; i < n; i++) {
        float sum = 0.0f;
        int count = 0;

        int start = std::max(0, i - window);
        int end   = std::min(n - 1, i + window);

        for (int j = start; j <= end; j++) {
            sum += input[j];
            count++;
        }
        output[i] = sum / count;
    }
}

void cpuDerivative(
    const std::vector<float>& input,
    std::vector<float>& output
) {
    int n = input.size();
    for (int i = 0; i < n - 1; i++) {
        output[i] = input[i + 1] - input[i];
    }
}

// ------------------------------------
// Main
// ------------------------------------
int main() {
    const int N = 20'000'000;   // 20 million samples
    const int WINDOW = 8;

    std::cout << "Generating signal (" << N << " samples)...\n";

    // Generate input signal
    std::vector<float> signal(N);
    for (int i = 0; i < N; i++) {
        float t = static_cast<float>(i) / N;
        signal[i] = std::sin(2.0f * M_PI * 5.0f * t)
                    + 0.1f * std::sin(2.0f * M_PI * 50.0f * t);
    }

    // CPU outputs
    std::vector<float> cpuAvg(N);
    std::vector<float> cpuDeriv(N);

    // GPU outputs
    std::vector<float> gpuAvg(N);
    std::vector<float> gpuDeriv(N);

    // ------------------------------------
    // CPU Timing
    // ------------------------------------
    auto cpuStart = std::chrono::high_resolution_clock::now();
    cpuMovingAverage(signal, cpuAvg, WINDOW);
    cpuDerivative(cpuAvg, cpuDeriv);
    auto cpuEnd = std::chrono::high_resolution_clock::now();

    double cpuTime =
        std::chrono::duration<double, std::milli>(cpuEnd - cpuStart).count();

    // ------------------------------------
    // GPU Memory Allocation
    // ------------------------------------
    float *d_input, *d_avg, *d_deriv;
    size_t size = N * sizeof(float);

    cudaMalloc(&d_input, size);
    cudaMalloc(&d_avg, size);
    cudaMalloc(&d_deriv, size);

    cudaMemcpy(d_input, signal.data(), size, cudaMemcpyHostToDevice);

    // ------------------------------------
    // GPU Timing
    // ------------------------------------
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    launchMovingAverageKernel(d_input, d_avg, N, WINDOW);
    launchDerivativeKernel(d_avg, d_deriv, N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float gpuTime;
    cudaEventElapsedTime(&gpuTime, start, stop);

    cudaMemcpy(gpuAvg.data(), d_avg, size, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpuDeriv.data(), d_deriv, size, cudaMemcpyDeviceToHost);

    // ------------------------------------
    // Cleanup
    // ------------------------------------
    cudaFree(d_input);
    cudaFree(d_avg);
    cudaFree(d_deriv);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    // ------------------------------------
    // Save Outputs
    // ------------------------------------
    const int SAVE_SAMPLES = 100000; // 100k samples

    writeCSV(
        "data/input_signal.csv",
        std::vector<float>(signal.begin(), signal.begin() + SAVE_SAMPLES)
    );

    writeCSV(
        "data/output_signal.csv",
        std::vector<float>(gpuDeriv.begin(), gpuDeriv.begin() + SAVE_SAMPLES)
    );

    std::ofstream log("logs/timing.txt");
    log << "Signal size: " << N << "\n";
    log << "CPU time (ms): " << cpuTime << "\n";
    log << "GPU time (ms): " << gpuTime << "\n";
    log << "Speedup: " << cpuTime / gpuTime << "x\n";
    log.close();

    // ------------------------------------
    // Console Output
    // ------------------------------------
    std::cout << "CPU time: " << cpuTime << " ms\n";
    std::cout << "GPU time: " << gpuTime << " ms\n";
    std::cout << "Speedup: " << cpuTime / gpuTime << "x\n";
    std::cout << "Done.\n";

    return 0;
}
