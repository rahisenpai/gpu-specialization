#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include "sobel.h"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: ./image_processor --input_dir <dir> --output_dir <dir>\n";
        return 1;
    }

    std::string inputDir, outputDir;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--input_dir") inputDir = argv[++i];
        else if (arg == "--output_dir") outputDir = argv[++i];
    }

    fs::create_directories(outputDir);
    std::ofstream logFile("logs/gpu_timing.txt");

    for (const auto& entry : fs::directory_iterator(inputDir)) {
        std::string inputPath = entry.path().string();
        std::string outputPath = outputDir + "/" + entry.path().filename().string();

        cv::Mat img = cv::imread(inputPath, cv::IMREAD_GRAYSCALE);
        int width = img.cols;
        int height = img.rows;
        size_t size = width * height * sizeof(unsigned char);

        unsigned char *d_input, *d_output;
        cudaMalloc(&d_input, size);
        cudaMalloc(&d_output, size);

        cudaMemcpy(d_input, img.data, size, cudaMemcpyHostToDevice);

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        cudaEventRecord(start);
        launchSobelKernel(d_input, d_output, width, height);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms;
        cudaEventElapsedTime(&ms, start, stop);
        logFile << entry.path().filename() << ": " << ms << " ms\n";

        cv::Mat output(height, width, CV_8UC1);
        cudaMemcpy(output.data, d_output, size, cudaMemcpyDeviceToHost);

        cv::imwrite(outputPath, output);

        cudaFree(d_input);
        cudaFree(d_output);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    logFile.close();
    return 0;
}
