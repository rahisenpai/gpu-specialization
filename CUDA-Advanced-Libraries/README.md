# GPU-Accelerated Large-Scale Signal Processing Using CUDA

## Overview
This project demonstrates large-scale signal processing using GPU acceleration with CUDA.
A large one-dimensional time-series signal is generated and processed using custom CUDA kernels.
The goal is to highlight how GPU parallelism significantly accelerates data-parallel signal processing workloads compared to a CPU-only implementation.

## Features
- Custom CUDA kernels for signal processing
- Moving average filter for signal smoothing
- Discrete derivative for change detection
- CPU vs GPU performance comparison
- Processing of tens of millions of samples
- Minimal dependencies (CUDA + C++ only)

## GPU Implementation
The project uses NVIDIA CUDA to parallelize signal processing operations.
Each CUDA thread processes one signal sample, enabling massive parallelism.
Two kernels are implemented:
1. Moving Average Filter – performs windowed averaging on the signal
2. Discrete Derivative – computes sample-to-sample differences

CUDA events are used to accurately measure GPU execution time.

## Project Structure
cuda-signal-processing/  
├── src/  
│ ├── main.cu  
│ ├── kernels.cu  
│ └── kernels.h  
├── data/  
│ ├── input_signal.csv  
│ └── output_signal.csv  
├── logs/  
│ └── timing.txt  
├── Makefile  
├── run.sh  
├── README.md  
└── report.md  


## Requirements
- NVIDIA GPU with CUDA support
- CUDA Toolkit (nvcc)
- GNU C++ compiler (gcc/g++)
- Linux / WSL / Coursera GPU Lab

No external libraries or datasets are required.

## Build Instructions
From the project root:
```bash
make
```

## Run Instructions
```bash
./run.sh
```