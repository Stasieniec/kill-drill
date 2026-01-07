#!/usr/bin/env python3
"""
Inspect HDF5 datasets to verify audio content.
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
import os

def inspect_hdf5(path):
    print(f"--- Inspecting {os.path.basename(path)} ---")
    if not os.path.exists(path):
        print("  File not found!")
        return

    try:
        with h5py.File(path, 'r') as f:
            print(f"  Keys: {list(f.keys())}")
            
            # Check 'speech' or 'noise' group
            group_name = list(f.keys())[0]
            group = f[group_name]
            print(f"  Group '{group_name}' size: {len(group)}")
            
            # Get first few samples
            keys = list(group.keys())[:3]
            for k in keys:
                data = group[k][()]
                print(f"  Sample '{k}':")
                print(f"    Shape: {data.shape}")
                print(f"    Type: {data.dtype}")
                print(f"    Min: {data.min()}, Max: {data.max()}, Mean: {data.mean()}")
                
                # Check for silence
                if np.abs(data).max() < 1e-6:
                    print("    ⚠️ WARNING: SILENT SAMPLE")
                
                # Check for clipping
                if np.abs(data).max() > 1.0:
                    print("    ⚠️ WARNING: CLIPPING DETECTED (DeepFilterNet expects float32 in -1..1 usually, or int16)")

    except Exception as e:
        print(f"  Error reading file: {e}")
    print()

if __name__ == "__main__":
    base_dir = "dataset_dental/hdf5"
    files = [
        "train_speech.hdf5",
        "train_noise.hdf5",
        "valid_speech.hdf5",
        "valid_noise.hdf5"
    ]
    
    for f in files:
        inspect_hdf5(os.path.join(base_dir, f))

