# Installation Guide - Python 3.13 Compatible

## The Issue

You have Python 3.13, which is very new. PyTorch doesn't yet have pre-built wheels with CUDA support for Python 3.13. You have two options:

## Option A: Install Python 3.12 (Recommended)

Python 3.12 has full PyTorch CUDA support:

```bash
# Install Python 3.12
sudo apt update
sudo apt install python3.12 python3.12-venv python3.12-dev

# Verify installation
python3.12 --version
```

Then run the quick setup:
```bash
./quick_setup.sh
```

The script will automatically detect and use Python 3.12.

## Option B: Use Python 3.13 with CPU-only PyTorch (Not Recommended)

If you want to continue with Python 3.13, you'll get CPU-only PyTorch (very slow):

```bash
cd /home/stas/Desktop/kill-drill
source venv/bin/activate  # If venv already exists

# Install PyTorch (will be CPU-only for Python 3.13)
pip install torch torchaudio

# Install other dependencies
pip install maturin poetry h5py librosa soundfile loguru numpy icecream

# Install HDF5 library
sudo apt install libhdf5-dev

# Build Rust bindings
cd DeepFilterNet
maturin develop --release -m pyDF/Cargo.toml
maturin develop --release -m pyDF-data/Cargo.toml

cd ..
```

## Verify CUDA Support

After installation, check if CUDA is available:

```bash
source venv/bin/activate
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

You should see `CUDA available: True` for GPU training.

## Manual Step-by-Step (with Python 3.12)

### 1. Install System Dependencies

```bash
# Install Python 3.12
sudo apt install python3.12 python3.12-venv python3.12-dev

# Install HDF5
sudo apt install libhdf5-dev

# Install Rust (if not already installed)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source ~/.cargo/env
```

### 2. Create Virtual Environment

```bash
cd /home/stas/Desktop/kill-drill

# Remove old venv if it exists with wrong Python
rm -rf venv

# Create new venv with Python 3.12
python3.12 -m venv venv
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip wheel setuptools
```

### 3. Install Python Dependencies

```bash
# PyTorch with CUDA 12.1
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Verify CUDA
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Other dependencies
pip install maturin poetry h5py librosa soundfile loguru numpy icecream
```

### 4. Install DeepFilterNet

```bash
# Install DeepFilterNet Python dependencies
cd DeepFilterNet/DeepFilterNet
poetry install -E train --no-root

# Build Rust bindings
cd ../..
cd DeepFilterNet

# Build pyDF (core library)
maturin develop --release -m pyDF/Cargo.toml

# Build pyDF-data (dataset loader)
maturin develop --release -m pyDF-data/Cargo.toml

cd ..
```

### 5. Prepare Datasets

```bash
export PYTHONPATH="/home/stas/Desktop/kill-drill/DeepFilterNet/DeepFilterNet:$PYTHONPATH"
python prepare_hdf5_datasets.py
```

This will create HDF5 files in `dataset_dental/hdf5/`.

### 6. Start Training

```bash
cd DeepFilterNet/DeepFilterNet

python df/train.py \
    ../../dataset_dental/hdf5/dataset.cfg \
    ../../dataset_dental/hdf5 \
    ../../dental_model
```

## Troubleshooting

### "Could not find a version that satisfies the requirement torchaudio"

**Cause**: Python 3.13 doesn't have PyTorch wheels with CUDA yet.

**Solution**: Install Python 3.12 or 3.11:
```bash
sudo apt install python3.12 python3.12-venv python3.12-dev
```

### "libhdf5.so: cannot open shared object file"

**Cause**: HDF5 library not installed.

**Solution**:
```bash
sudo apt install libhdf5-dev
# Or try static build:
cd DeepFilterNet
maturin develop --release --features hdf5-static -m pyDF-data/Cargo.toml
```

### Training is extremely slow

**Cause**: Using CPU instead of GPU.

**Solution**: Verify CUDA is available:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If False, reinstall PyTorch:
```bash
pip uninstall torch torchaudio
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### "CUDA out of memory"

**Cause**: Batch size too large for 6GB VRAM.

**Solution**: Edit `dental_model/config.ini`:
```ini
[train]
batch_size = 2  # Reduce from 4 to 2
max_sample_len_s = 3.0  # Reduce from 5.0 to 3.0
```

