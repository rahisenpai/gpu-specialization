## Project Report

The objective of this project is to demonstrate how GPU acceleration can be used to efficiently process large-scale signal data. A one-dimensional time-series signal containing tens of millions of samples is generated and processed using custom CUDA kernels.

Two signal processing operations are implemented on the GPU: a moving average filter for smoothing noisy signals and a discrete derivative for detecting changes between consecutive samples. Each CUDA thread processes an individual signal element, making the workload highly data-parallel and well suited for GPU execution.

To evaluate the benefits of GPU acceleration, equivalent CPU implementations of the same algorithms are also executed. Execution time is measured for both CPU and GPU versions, and the results clearly show a significant performance improvement when using the GPU for large input sizes.

This project highlights key concepts learned in the course, including CUDA kernel design, device memory management, and performance measurement using CUDA events. The experience demonstrates how GPUs can be effectively leveraged for large-scale numerical and signal processing workloads.