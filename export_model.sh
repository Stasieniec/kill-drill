#!/bin/bash
# ==============================================================================
# Export Fine-Tuned Model for Deployment (e.g. Raspberry Pi)
# ==============================================================================

set -e

# Ensure environment
if [ -z "$CONDA_PREFIX" ]; then
    echo "Error: Activate 'dental_clean' first!"
    exit 1
fi

export PYTHONPATH="$PWD/DeepFilterNet/DeepFilterNet:$PYTHONPATH"

# Output directory
mkdir -p exported_models

echo "Exporting DeepFilterNet3 model..."

# Usage: python -m df.scripts.export <model_base_dir> <output_dir>
# It typically looks for checkpoints in model_base_dir
python -m df.scripts.export \
    dental_model \
    exported_models/dental_model_exported

echo "========================================"
echo "✓ Model exported to: exported_models/dental_model_exported"
echo "========================================"
echo "To run on Raspberry Pi:"
echo "1. Copy 'exported_models/dental_model_exported' to the Pi."
echo "2. Install Rust and DeepFilterNet runtime on Pi:"
echo "   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
echo "   cargo install deep_filter"
echo "3. Run live:"
echo "   deep-filter -m dental_model_exported/ --list-devices"
echo "   deep-filter -m dental_model_exported/ -D <mic_id> -O <speaker_id>"

