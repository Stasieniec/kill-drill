#!/bin/bash
# ==============================================================================
# Run Denoising Helper
# ==============================================================================

set -e

# Ensure we are in the project root
cd /home/stas/Desktop/kill-drill

# Check if file argument is provided
if [ $# -eq 0 ]; then
    echo "Usage: ./run_denoise.sh <path_to_audio_file>"
    exit 1
fi

INPUT_FILE="$1"

# Set PYTHONPATH
export PYTHONPATH="/home/stas/Desktop/kill-drill/DeepFilterNet/DeepFilterNet:$PYTHONPATH"

# Check if we are in a conda environment
if [ -z "$CONDA_PREFIX" ]; then
    echo "⚠ Warning: No Conda environment detected."
    echo "  Please run: conda activate dental_clean"
    echo "  Then try again."
    exit 1
fi

echo "Running denoising on: $INPUT_FILE"
echo "Environment: $CONDA_DEFAULT_ENV"
echo ""

python denoise_file.py "$INPUT_FILE"

