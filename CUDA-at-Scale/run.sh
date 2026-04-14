#!/bin/bash

mkdir -p data/output logs

echo "Running GPU image processing..."
./image_processor --input_dir data/input --output_dir data/output

echo "Done. Results saved in data/output and logs/"
