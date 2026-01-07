# DeepFilterNet Fine-tuning for Dental Noise Removal

This guide explains how to fine-tune DeepFilterNet to remove dental machinery noise (drills, suction devices) while preserving human speech.

## Dataset Overview

Your dataset contains:
- **Speech**: 1,089 LibriSpeech (dev-clean-2) FLAC files - clean human speech
- **Noise**: 266 dental noise WAV files (10-second chunks at 48kHz)
  - Dental drill sounds
  - Dental suction device sounds

## Quick Start (Automated)

If you want to run everything automatically:

```bash
./setup_and_train.sh
```

## Step-by-Step Guide (Manual)

### Prerequisites

1. **Python 3.9+** with pip
2. **Rust** - Install via:
   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   source ~/.cargo/env
   ```
3. **CUDA Toolkit** - For GPU training
4. **HDF5 libraries** (Ubuntu/Debian):
   ```bash
   sudo apt install libhdf5-dev
   ```

### Step 1: Create Virtual Environment

```bash
cd /home/stas/Desktop/kill-drill
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install Dependencies

```bash
# PyTorch with CUDA (adjust cu121 to match your CUDA version)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Build tools
pip install maturin poetry

# Other dependencies
pip install h5py librosa soundfile loguru numpy icecream

# DeepFilterNet dependencies
cd DeepFilterNet/DeepFilterNet
poetry install -E train --no-root
```

### Step 3: Build Rust Bindings

```bash
cd /home/stas/Desktop/kill-drill/DeepFilterNet

# Build core library
maturin develop --release -m pyDF/Cargo.toml

# Build data loading library
maturin develop --release -m pyDF-data/Cargo.toml
```

### Step 4: Prepare HDF5 Datasets

```bash
cd /home/stas/Desktop/kill-drill
export PYTHONPATH="$PWD/DeepFilterNet/DeepFilterNet:$PYTHONPATH"
python prepare_hdf5_datasets.py
```

This creates:
- `dataset_dental/hdf5/train_speech.hdf5`
- `dataset_dental/hdf5/train_noise.hdf5`
- `dataset_dental/hdf5/valid_speech.hdf5`
- `dataset_dental/hdf5/valid_noise.hdf5`
- `dataset_dental/hdf5/test_speech.hdf5`
- `dataset_dental/hdf5/test_noise.hdf5`
- `dataset_dental/hdf5/dataset.cfg`

### Step 5: Start Training

```bash
cd /home/stas/Desktop/kill-drill/DeepFilterNet/DeepFilterNet
python df/train.py \
    /home/stas/Desktop/kill-drill/dataset_dental/hdf5/dataset.cfg \
    /home/stas/Desktop/kill-drill/dataset_dental/hdf5 \
    /home/stas/Desktop/kill-drill/dental_model
```

## Configuration

The training configuration is in `dental_model/config.ini`. Key parameters for RTX Ada 1000 (6GB VRAM):

| Parameter | Value | Description |
|-----------|-------|-------------|
| `batch_size` | 4 | Reduce if OOM, increase if GPU has headroom |
| `max_sample_len_s` | 5.0 | Audio sample length in seconds |
| `lr` | 1e-4 | Learning rate (lower for fine-tuning) |
| `max_epochs` | 50 | Maximum training epochs |
| `dataloader_snrs` | -10 to 20 dB | Signal-to-noise ratios for training |

### Adjusting for GPU Memory

If you get out-of-memory (OOM) errors:
1. Reduce `batch_size` (try 2 or even 1)
2. Reduce `max_sample_len_s` (try 3.0)
3. Reduce `num_prefetch_batches`

If training is too slow:
1. Increase `batch_size` (monitor GPU memory with `nvidia-smi`)
2. Increase `num_workers`

## Using Your Trained Model

After training completes, enhance audio files:

```bash
# Using Python
python df/enhance.py -m /home/stas/Desktop/kill-drill/dental_model path/to/noisy_audio.wav

# Output will be in ./out/ directory by default
# Specify output directory with -o
python df/enhance.py -m /home/stas/Desktop/kill-drill/dental_model -o ./enhanced/ path/to/noisy_audio.wav
```

## Monitoring Training

Training logs are saved to:
- `dental_model/train.log` - Full training log
- `dental_model/checkpoints/` - Model checkpoints
- `dental_model/summaries/` - Audio samples during training

Monitor GPU usage:
```bash
watch -n 1 nvidia-smi
```

## Tips for Better Results

1. **More Noise Data**: Record real dental clinic noise if possible
2. **Varied SNRs**: The config includes SNRs from -10 to 20 dB for robust training
3. **Data Augmentation**: The config enables reverb and interfering speaker augmentation
4. **Longer Training**: If validation loss keeps decreasing, increase `max_epochs`
5. **Fine-tuning from Pretrained**: Consider starting from DeepFilterNet3 weights

## Troubleshooting

### "CUDA out of memory"
- Reduce `batch_size` in config.ini
- Reduce `max_sample_len_s`

### "libhdf5.so not found"
```bash
sudo apt install libhdf5-dev
# Or try static HDF5:
maturin develop --release --features hdf5-static -m pyDF-data/Cargo.toml
```

### "Module libdf not found"
Ensure PYTHONPATH includes DeepFilterNet:
```bash
export PYTHONPATH="/home/stas/Desktop/kill-drill/DeepFilterNet/DeepFilterNet:$PYTHONPATH"
```

### Training is very slow
- Check GPU is being used: `nvidia-smi` should show python process
- Ensure PyTorch CUDA version matches your CUDA toolkit
- Increase `num_workers` for faster data loading

