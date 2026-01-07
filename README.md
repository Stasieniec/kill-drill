# Kill-Drill: Dental Noise Cancellation

This project uses **DeepFilterNet3** to remove dental drill and machinery noise while preserving human speech. It is fine-tuned on a custom dataset of dental sounds.

## 🚀 Quick Start

### 1. Prerequisites
- **NVIDIA GPU** (Tested on RTX Ada 1000)
- **Linux** (Tested on Ubuntu/Generic Linux)
- **Anaconda** or Miniconda installed

### 2. Installation
Run the clean installation script. This sets up a Conda environment (`dental_clean`) with Python 3.12, compiles the Rust bindings, and prepares the data.

```bash
./clean_install_py312.sh
```

### 3. Training (Fine-tuning)
We fine-tune the official DeepFilterNet3 model. This approach is superior to training from scratch as it preserves the model's understanding of speech.

```bash
conda activate dental_clean
./fine_tune.sh
```
*Training will take a few hours. Monitor the loss; it should stay low (< 0.05).*

### 4. Real-time Demo
Use your microphone and headphones to test the noise cancellation live.

```bash
conda activate dental_clean
python realtime_demo.py --gain 2.0
```
- **Controls**: Ctrl+C to exit.
- **Args**: `--gain` controls input volume, `--latency` controls buffer size (default 0.1s).

### 5. File Denoising
To clean a specific recording (MP3, WAV, FLAC):

```bash
conda activate dental_clean
./run_denoise.sh my_data/example_recording.mp3
```
Output will be saved to `enhanced_output/`.

---

## 🛠 Project Structure

- **`dental_model/`**: Contains the fine-tuned model checkpoints and config.
- **`dataset_dental/`**: Raw training data (Speech + Noise).
- **`DeepFilterNet/`**: The core source code.
- **Scripts**:
  - `clean_install_py312.sh`: **start here**. Complete setup from scratch.
  - `fine_tune.sh`: Downloads pretrained weights and starts fine-tuning.
  - `prepare_hdf5_datasets.py`: Converts audio to HDF5 (ensures `float32`).
  - `realtime_demo.py`: Live audio processing script.

## ⚠️ Troubleshooting

**"Audio sounds like white noise / static"**
- Cause: Mismatch in data types (int16 vs float32) during training.
- Fix: Ensure `prepare_hdf5_datasets.py` was used (it forces float32) and retrain.

**"ModuleNotFoundError: No module named 'libdf'"**
- Cause: Rust bindings not found or Python version mismatch (3.13 is NOT supported).
- Fix: Use the `dental_clean` environment (Python 3.12) created by the install script.

