# Batch GPU Image Processing using CUDA

This project demonstrates GPU-accelerated image processing using custom CUDA kernels.
A large batch of grayscale images is processed on the GPU using Sobel edge detection.

## Project Features
- Custom CUDA Sobel kernel
- Batch processing of hundreds of images
- OpenCV for image input/output
- GPU execution time measurement
- Command-line interface

## Requirements
- NVIDIA GPU with CUDA support
- CUDA Toolkit
- OpenCV (opencv4)

## Build Instructions
```bash
make
```

## Run Instructions
```bash
./run.sh
```