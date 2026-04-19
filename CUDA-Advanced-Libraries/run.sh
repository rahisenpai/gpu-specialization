#!/bin/bash

set -e

echo "Starting CUDA Signal Processing Project..."

# Create required directories
mkdir -p data logs

# Build the project
echo "Building project..."
make

# Run the program
echo "Running GPU signal processing..."
./signal_processor

echo "Execution complete."
echo "Results generated:"
echo "  - data/input_signal.csv"
echo "  - data/output_signal.csv"
echo "  - logs/timing.txt"
