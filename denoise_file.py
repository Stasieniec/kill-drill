#!/usr/bin/env python3
"""
Denoise a specific audio file using the trained dental model.

Usage:
    python denoise_file.py my_data/example_recording.mp3
"""

import sys
import os
import argparse
from pathlib import Path
import torch
import torchaudio

# Add DeepFilterNet to path so we can import modules
sys.path.insert(0, '/home/stas/Desktop/kill-drill/DeepFilterNet/DeepFilterNet')

from df.enhance import init_df, enhance, save_audio
from df.io import load_audio

def main():
    parser = argparse.ArgumentParser(description="Denoise an audio file using the dental model")
    parser.add_argument("input_file", help="Path to input audio file (mp3, wav, flac)")
    parser.add_argument("--model", "-m", default="/home/stas/Desktop/kill-drill/dental_model", help="Path to trained model")
    parser.add_argument("--output-dir", "-o", default="enhanced_output", help="Directory to save output")
    args = parser.parse_args()

    input_path = Path(args.input_file)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        sys.exit(1)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    print(f"=" * 60)
    print(f"DeepFilterNet Dental Denoising")
    print(f"=" * 60)
    
    # 1. Load Model
    print(f"\n[1/3] Loading model from {args.model}...")
    try:
        # init_df returns: model, df_state, suffix, epoch
        model, df_state, _, _ = init_df(args.model, post_filter=True)
        model.eval()
        print("      ✓ Model loaded successfully")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"      ✗ Error loading model: {e}")
        sys.exit(1)

    # 2. Load Audio
    print(f"\n[2/3] Loading audio: {input_path.name}...")
    try:
        # DeepFilterNet expects 48kHz. load_audio handles resampling.
        # It returns (audio_tensor, meta)
        audio, meta = load_audio(str(input_path), sr=48000)
        print(f"      ✓ Audio loaded: {audio.shape[1]/48000:.1f} seconds")
        print(f"      Stats: Min={audio.min():.4f}, Max={audio.max():.4f}, Mean={audio.mean():.4f}, Std={audio.std():.4f}")
        
        # NORMALIZE INPUT: Scale to approximately -1..1 range if it's too quiet or loud
        # DeepFilterNet works best with unit variance or standard -1..1 audio
        max_val = audio.abs().max()
        if max_val > 0:
            scale_factor = 0.8 / max_val
            audio = audio * scale_factor
            print(f"      → Normalized input (scale={scale_factor:.2f})")
            print(f"      New Stats: Min={audio.min():.4f}, Max={audio.max():.4f}")

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"      ✗ Error loading audio: {e}")
        sys.exit(1)

    # 3. Enhance
    print(f"\n[3/3] Denoising...")
    try:
        # enhance() takes [channels, time]
        enhanced = enhance(model, df_state, audio, pad=True)
        
        print(f"      Output Stats: Min={enhanced.min():.4f}, Max={enhanced.max():.4f}, Mean={enhanced.mean():.4f}")
        
        # Save output
        output_filename = f"{input_path.stem}_enhanced.wav"
        output_path = output_dir / output_filename
        
        # save_audio expects [channels, time]
        save_audio(str(output_path), enhanced, sr=48000)
        
        print(f"\nSUCCESS!")
        print(f"Enhanced file saved to: {output_path}")
        print(f"You can listen to it to hear the noise removal result.")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"      ✗ Error during enhancement: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

