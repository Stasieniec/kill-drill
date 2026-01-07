#!/usr/bin/env python3
"""
Prepare HDF5 datasets for DeepFilterNet fine-tuning on dental noise.

This script:
1. Splits speech and noise data into train/valid/test sets
2. Creates text file lists for each split
3. Runs prepare_data.py to generate HDF5 files
4. Creates the dataset.cfg configuration

Usage:
    python prepare_hdf5_datasets.py
"""

import os
import sys
import glob
import random
import json
import subprocess
from pathlib import Path

# === CONFIGURATION ===
DATASET_ROOT = Path("/home/stas/Desktop/kill-drill/dataset_dental")
OUTPUT_DIR = Path("/home/stas/Desktop/kill-drill/dataset_dental/hdf5")
DEEPFILTERNET_DIR = Path("/home/stas/Desktop/kill-drill/DeepFilterNet/DeepFilterNet")

# Split ratios
TRAIN_RATIO = 0.8
VALID_RATIO = 0.1
TEST_RATIO = 0.1

# Sample rate for DeepFilterNet
SAMPLE_RATE = 48000

# Random seed for reproducibility
SEED = 42


def collect_audio_files(directory: Path, extensions: tuple = (".wav", ".flac")) -> list:
    """Collect all audio files from a directory."""
    files = []
    for ext in extensions:
        files.extend(glob.glob(str(directory / f"*{ext}")))
    return sorted(files)


def split_data(files: list, train_ratio: float, valid_ratio: float, seed: int = 42) -> dict:
    """Split files into train/valid/test sets."""
    random.seed(seed)
    shuffled = files.copy()
    random.shuffle(shuffled)
    
    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_valid = int(n * valid_ratio)
    
    return {
        "train": shuffled[:n_train],
        "valid": shuffled[n_train:n_train + n_valid],
        "test": shuffled[n_train + n_valid:]
    }


def write_file_list(files: list, output_path: Path, working_dir: Path) -> None:
    """Write a text file listing audio files (relative paths)."""
    with open(output_path, "w") as f:
        for file in files:
            # Write relative path from working_dir
            rel_path = os.path.relpath(file, working_dir)
            f.write(f"{rel_path}\n")
    print(f"  Written {len(files)} files to {output_path}")


def create_hdf5(data_type: str, file_list: Path, output_hdf5: Path, working_dir: Path) -> bool:
    """Run prepare_data.py to create HDF5 file."""
    # Use -m to run as module from the root of the package
    
    # We need absolute paths for the arguments because we'll change CWD
    abs_file_list = file_list.resolve()
    abs_output_hdf5 = output_hdf5.resolve()
    
    cmd = [
        sys.executable,
        "-m", "df.scripts.prepare_data",
        data_type,                    # 'speech' or 'noise'
        str(abs_file_list),           # Text file with audio paths
        str(abs_output_hdf5),         # Output HDF5 file
        "--sr", str(SAMPLE_RATE),
        "--num_workers", "4",
        "--mono",
        "--dtype", "float32"          # FORCE float32 to avoid int16 mismatch
    ]
    
    print(f"\n  Running: {' '.join(cmd)}")
    
    # Prepare environment with PYTHONPATH
    env = os.environ.copy()
    
    # Run from the package root
    package_root = DEEPFILTERNET_DIR
    
    result = subprocess.run(
        cmd,
        cwd=package_root,
        env=env,
        capture_output=False
    )
    
    return result.returncode == 0


def create_dataset_config(output_dir: Path) -> None:
    """Create dataset.cfg file for DeepFilterNet training."""
    config = {
        "train": [
            ["train_speech.hdf5", 1.0],
            ["train_noise.hdf5", 1.0]
        ],
        "valid": [
            ["valid_speech.hdf5", 1.0],
            ["valid_noise.hdf5", 1.0]
        ],
        "test": [
            ["test_speech.hdf5", 1.0],
            ["test_noise.hdf5", 1.0]
        ]
    }
    
    config_path = output_dir / "dataset.cfg"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)
    
    print(f"\nCreated dataset config: {config_path}")


def main():
    print("=" * 60)
    print("DeepFilterNet Dataset Preparation for Dental Noise")
    print("=" * 60)
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # === COLLECT FILES ===
    print("\n[1/4] Collecting audio files...")
    
    speech_dir = DATASET_ROOT / "speech"
    noise_dir = DATASET_ROOT / "noise"
    
    speech_files = collect_audio_files(speech_dir, (".flac", ".wav"))
    noise_files = collect_audio_files(noise_dir, (".wav", ".flac"))
    
    print(f"  Found {len(speech_files)} speech files")
    print(f"  Found {len(noise_files)} noise files")
    
    if len(speech_files) == 0 or len(noise_files) == 0:
        print("ERROR: No audio files found!")
        return 1
    
    # === SPLIT DATA ===
    print("\n[2/4] Splitting data into train/valid/test...")
    
    speech_splits = split_data(speech_files, TRAIN_RATIO, VALID_RATIO, SEED)
    noise_splits = split_data(noise_files, TRAIN_RATIO, VALID_RATIO, SEED)
    
    for split in ["train", "valid", "test"]:
        print(f"  {split}: {len(speech_splits[split])} speech, {len(noise_splits[split])} noise")
    
    # === CREATE FILE LISTS ===
    print("\n[3/4] Creating file lists...")
    
    file_lists = {}
    for split in ["train", "valid", "test"]:
        # Speech file lists
        speech_list_path = OUTPUT_DIR / f"{split}_speech.txt"
        write_file_list(speech_splits[split], speech_list_path, OUTPUT_DIR)
        file_lists[f"{split}_speech"] = speech_list_path
        
        # Noise file lists
        noise_list_path = OUTPUT_DIR / f"{split}_noise.txt"
        write_file_list(noise_splits[split], noise_list_path, OUTPUT_DIR)
        file_lists[f"{split}_noise"] = noise_list_path
    
    # === CREATE HDF5 FILES ===
    print("\n[4/4] Creating HDF5 datasets (this may take a while)...")
    
    success_count = 0
    total_count = 6  # 3 splits x 2 types (speech, noise)
    
    for split in ["train", "valid", "test"]:
        # Speech HDF5
        print(f"\n  Creating {split} speech dataset...")
        speech_hdf5 = OUTPUT_DIR / f"{split}_speech.hdf5"
        if create_hdf5("speech", file_lists[f"{split}_speech"], speech_hdf5, OUTPUT_DIR):
            success_count += 1
        
        # Noise HDF5
        print(f"\n  Creating {split} noise dataset...")
        noise_hdf5 = OUTPUT_DIR / f"{split}_noise.hdf5"
        if create_hdf5("noise", file_lists[f"{split}_noise"], noise_hdf5, OUTPUT_DIR):
            success_count += 1
    
    # === CREATE DATASET CONFIG ===
    create_dataset_config(OUTPUT_DIR)
    
    # === SUMMARY ===
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"HDF5 files created: {success_count}/{total_count}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"\nFiles created:")
    for f in sorted(OUTPUT_DIR.glob("*.hdf5")):
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  - {f.name} ({size_mb:.1f} MB)")
    
    print(f"\nDataset config: {OUTPUT_DIR / 'dataset.cfg'}")
    
    print("\n" + "=" * 60)
    print("NEXT STEPS")
    print("=" * 60)
    print("""
To start training, run:

    cd /home/stas/Desktop/kill-drill/DeepFilterNet/DeepFilterNet
    python df/train.py \\
        /home/stas/Desktop/kill-drill/dataset_dental/hdf5/dataset.cfg \\
        /home/stas/Desktop/kill-drill/dataset_dental/hdf5 \\
        /home/stas/Desktop/kill-drill/dental_model

This will create a new model in 'dental_model' directory.
""")
    
    return 0 if success_count == total_count else 1


if __name__ == "__main__":
    sys.exit(main())

