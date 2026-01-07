#!/usr/bin/env python3
"""
Quick test to verify the trained model loads and works.
"""

import sys
sys.path.insert(0, '/home/stas/Desktop/kill-drill/DeepFilterNet/DeepFilterNet')

import torch
import numpy as np
from df.enhance import init_df, enhance

print("=" * 60)
print("Testing Dental Noise Model")
print("=" * 60)
print()

# Load model
model_path = '/home/stas/Desktop/kill-drill/dental_model'
print(f"Loading model from: {model_path}")
model, df_state, suffix, epoch = init_df(model_path, post_filter=True)

print(f"✓ Model loaded successfully")
print(f"  Epoch: {epoch}")
print(f"  Suffix: {suffix}")
print(f"  Device: {next(model.parameters()).device}")
print()

# Test with dummy audio
print("Testing with dummy audio (1 second)...")
sample_rate = 48000
duration = 1.0
audio = torch.randn(1, int(sample_rate * duration))

print(f"  Input shape: {audio.shape}")

# Enhance
enhanced = enhance(model, df_state, audio, pad=True)

print(f"  Output shape: {enhanced.shape}")
print()
print("✓ Model is working correctly!")
print()
print("Ready for real-time demo. Run:")
print("  python realtime_demo.py")

