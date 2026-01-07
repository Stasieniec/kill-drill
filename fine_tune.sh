#!/bin/bash
# ==============================================================================
# Fine-tune DeepFilterNet3
# ==============================================================================

set -e

if [ -z "$CONDA_PREFIX" ]; then
    echo "Error: Activate 'dental_clean' first!"
    exit 1
fi

echo "========================================"
echo " 1. Preparing Fine-tuning"
echo "========================================"

# Python script to get weights
cat <<EOF > get_weights.py
import sys
import torch
from pathlib import Path
sys.path.insert(0, 'DeepFilterNet/DeepFilterNet')
from df.enhance import init_df

# Download/load DF3
print("Downloading DeepFilterNet3...")
model, _, _, _ = init_df(model_base_dir=None)
torch.save(model.state_dict(), "dental_model/pretrained_weights.pt")
print("Saved to dental_model/pretrained_weights.pt")
EOF

# Ensure model dir exists
mkdir -p dental_model

# Run it
python get_weights.py
rm get_weights.py

echo "========================================"
echo " 2. Resetting Training State & Config"
echo "========================================"
# Remove old checkpoints
rm -rf dental_model/checkpoints
rm -f dental_model/*.ckpt

# VITAL: Copy the OFFICIAL config from the downloaded model to ensure architecture matches
# The get_weights.py script above downloads to ~/.cache/DeepFilterNet/DeepFilterNet3
OFFICIAL_CONFIG="$HOME/.cache/DeepFilterNet/DeepFilterNet3/config.ini"

if [ -f "$OFFICIAL_CONFIG" ]; then
    echo "✓ Found official DeepFilterNet3 config"
    cp "$OFFICIAL_CONFIG" dental_model/config.ini
    
    # Update config safely using a python script
    cat <<EOF2 > update_config.py
import configparser
import os

config = configparser.ConfigParser()
config.read('dental_model/config.ini')

# Update paths and batch size
if not config.has_section('train'):
    config.add_section('train')

config.set('train', 'df_path', '$(pwd)/dataset_dental/hdf5/dataset.cfg')
config.set('train', 'batch_size', '4')

# Save
with open('dental_model/config.ini', 'w') as f:
    config.write(f)
print("✓ Config updated successfully")
EOF2

    python update_config.py
    rm update_config.py
else
    echo "⚠ Warning: Could not find official config at $OFFICIAL_CONFIG"
    echo "  We will try to proceed but architecture mismatch is likely."
fi

echo "========================================"
echo " 3. Starting Fine-tuning"
echo "========================================"
./train.sh

