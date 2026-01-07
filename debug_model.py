#!/usr/bin/env python3
"""
Test the model on a synthetic mix of training data.
This verifies if the model actually learned anything.
"""

import sys
import os
import torch
import torchaudio
import glob
import random
import numpy as np

# Add DeepFilterNet to path
sys.path.insert(0, '/home/stas/Desktop/kill-drill/DeepFilterNet/DeepFilterNet')
from df.enhance import init_df, enhance, save_audio
from df.io import load_audio

def main():
    print("=" * 60)
    print("Testing Model on Synthetic Training Data")
    print("=" * 60)

    # 1. Load random speech and noise files
    speech_files = glob.glob("dataset_dental/speech/*.flac")
    noise_files = glob.glob("dataset_dental/noise/*.wav")
    
    if not speech_files or not noise_files:
        print("Error: Could not find speech or noise files in dataset_dental/")
        return

    speech_file = random.choice(speech_files)
    noise_file = random.choice(noise_files)
    
    print(f"Speech: {speech_file}")
    print(f"Noise:  {noise_file}")

    # 2. Load audio
    s, _ = load_audio(speech_file, sr=48000)
    n, _ = load_audio(noise_file, sr=48000)
    
    # Trim to shortest
    min_len = min(s.shape[1], n.shape[1])
    s = s[:, :min_len]
    n = n[:, :min_len]
    
    # Create noisy mix (SNR 0dB)
    # Normalize rms
    s_rms = s.std()
    n_rms = n.std()
    target_snr_db = 0
    snr_linear = 10 ** (target_snr_db / 20)
    
    # Scale noise to match speech at 0dB SNR
    n_scaled = n * (s_rms / n_rms) / snr_linear
    
    noisy = s + n_scaled
    
    # Normalize mix to avoid clipping
    max_val = noisy.abs().max()
    noisy = noisy / max_val * 0.8
    
    print(f"Created mix with SNR {target_snr_db}dB. Duration: {min_len/48000:.1f}s")
    
    # 3. Load Model
    model_dir = "dental_model"
    print(f"Loading model from {model_dir}...")
    model, df_state, _, _ = init_df(model_dir, post_filter=True)
    model.eval()
    
    # 4. Enhance
    print("Enhancing...")
    enhanced = enhance(model, df_state, noisy, pad=True)
    
    # 5. Save results
    os.makedirs("debug_output", exist_ok=True)
    save_audio("debug_output/test_clean.wav", s, sr=48000)
    save_audio("debug_output/test_noise.wav", n, sr=48000)
    save_audio("debug_output/test_noisy_mix.wav", noisy, sr=48000)
    save_audio("debug_output/test_enhanced.wav", enhanced, sr=48000)
    
    print("\nResults saved to debug_output/:")
    print("  - test_clean.wav (Original Speech)")
    print("  - test_noise.wav (Original Noise)")
    print("  - test_noisy_mix.wav (Input to model)")
    print("  - test_enhanced.wav (Model Output)")
    
    print("\nPlease listen to 'test_enhanced.wav'.")
    print("If this sounds like noise, the training failed completely.")
    print("If this sounds good, your model works but fails on your MP3 file (domain mismatch).")

if __name__ == "__main__":
    main()

