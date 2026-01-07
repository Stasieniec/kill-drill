#!/bin/bash
# ==============================================================================
# Complete Clean Setup with Python 3.12
# ==============================================================================

set -e

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN} DeepFilterNet Clean Setup (Python 3.12)${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""

# Check for conda
if ! command -v conda &> /dev/null; then
    echo -e "${RED}Error: conda not found.${NC}"
    exit 1
fi

ENV_NAME="dental_clean"

echo -e "${YELLOW}Creating clean conda environment '${ENV_NAME}' with Python 3.12...${NC}"
# Remove if exists
conda remove -n ${ENV_NAME} --all -y &> /dev/null || true
# Create new
conda create -n ${ENV_NAME} python=3.12 -y

# We need to use 'conda run' or activate it
echo ""
echo -e "${YELLOW}Installing dependencies in '${ENV_NAME}'...${NC}"

# Install PyTorch and basic tools
conda run -n ${ENV_NAME} pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
conda run -n ${ENV_NAME} pip install maturin poetry h5py librosa soundfile loguru numpy icecream sounddevice

# Install DeepFilterNet python deps
echo ""
echo -e "${YELLOW}Installing DeepFilterNet dependencies...${NC}"
cd DeepFilterNet/DeepFilterNet
conda run -n ${ENV_NAME} poetry install -E train --no-root 2>/dev/null || conda run -n ${ENV_NAME} pip install -r requirements.txt || true
cd ../..

# Build Bindings
echo ""
echo -e "${YELLOW}Building Rust bindings...${NC}"
cd DeepFilterNet
# Force reinstall using the env's python and maturin
conda run -n ${ENV_NAME} maturin develop --release -m pyDF/Cargo.toml
# Try dynamic then static for HDF5
if ! conda run -n ${ENV_NAME} maturin develop --release -m pyDF-data/Cargo.toml; then
    echo "Trying static HDF5 build..."
    conda run -n ${ENV_NAME} maturin develop --release --features hdf5-static -m pyDF-data/Cargo.toml
fi
cd ..

# Verify bindings
echo ""
echo -e "${YELLOW}Verifying bindings...${NC}"
conda run -n ${ENV_NAME} python -c "import libdf; print(f'✓ libdf: {libdf.__file__}')"
conda run -n ${ENV_NAME} python -c "import libdfdata; print(f'✓ libdfdata: {libdfdata.__file__}')"

# Prepare Datasets (NOW IT WILL WORK!)
echo ""
echo -e "${YELLOW}Recreating HDF5 datasets (Correct Float32)...${NC}"
export PYTHONPATH="$PWD/DeepFilterNet/DeepFilterNet:$PYTHONPATH"
# We run the prepare script using the conda env
conda run -n ${ENV_NAME} --no-capture-output python prepare_hdf5_datasets.py

echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN} SETUP COMPLETE!${NC}"
echo -e "${GREEN}========================================${NC}"
echo ""
echo "To start training:"
echo "  1. conda activate ${ENV_NAME}"
echo "  2. ./train.sh"
echo ""

