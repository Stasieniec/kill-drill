#!/usr/bin/env python3
"""
Real-time DeepFilterNet Demo for Dental Noise Removal

This script captures audio from your microphone, processes it in real-time
through your trained model, and plays the enhanced audio through your headphones.

Usage:
    python realtime_demo.py
    
Controls:
    - Ctrl+C to stop
    - Adjust volume from your system settings
"""

import sys
import numpy as np
import sounddevice as sd
import torch
from queue import Queue
from threading import Event
import argparse

# Add DeepFilterNet to path
sys.path.insert(0, '/home/stas/Desktop/kill-drill/DeepFilterNet/DeepFilterNet')

from df.enhance import init_df, enhance
from df.io import resample


class RealtimeProcessor:
    def __init__(self, model_path, device='cuda', sample_rate=48000, 
                 block_duration=0.1, input_gain=1.0, verbose=True):
        """
        Initialize real-time audio processor.
        
        Args:
            model_path: Path to trained model directory
            device: 'cuda' or 'cpu'
            sample_rate: Audio sample rate (DeepFilterNet uses 48kHz)
            block_duration: Processing block size in seconds (smaller = lower latency)
            input_gain: Multiplier for input volume
            verbose: Print processing info
        """
        self.sample_rate = sample_rate
        self.block_duration = block_duration
        self.block_size = int(sample_rate * block_duration)
        self.input_gain = input_gain
        self.verbose = verbose
        
        print("=" * 60)
        print("DeepFilterNet Real-time Dental Noise Removal Demo")
        print("=" * 60)
        print()
        
        # Load model
        print(f"Loading model from: {model_path}")
        try:
            self.model, self.df_state, _, _ = init_df(model_path, post_filter=True)
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Trying with default config...")
            # Fallback if config is weird
            self.model, self.df_state, _, _ = init_df(model_path, config_allow_defaults=True, post_filter=True)

        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
        self.model.eval()
        
        if self.device.type == 'cuda':
            print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠ Using CPU (this will have higher latency)")
        
        print(f"✓ Model loaded successfully")
        print(f"  Sample rate: {sample_rate} Hz")
        print(f"  Block size: {self.block_size} samples ({block_duration*1000:.0f} ms)")
        print()
        
        # Audio buffers
        self.input_queue = Queue(maxsize=10)
        self.output_queue = Queue(maxsize=10)
        self.stop_event = Event()
        
    def audio_callback(self, indata, outdata, frames, time, status):
        """Callback for sounddevice stream."""
        if status:
            print(f"Status: {status}")
        
        # Put input audio in queue
        audio = indata[:, 0].copy()  # Take mono channel
        self.input_queue.put(audio)
        
        # Get processed audio from queue
        if not self.output_queue.empty():
            enhanced = self.output_queue.get()
            outdata[:, 0] = enhanced  # Left channel
            outdata[:, 1] = enhanced  # Right channel
        else:
            # If no processed audio ready, output silence
            outdata.fill(0)
    
    def process_audio(self):
        """Process audio from input queue and put in output queue."""
        with torch.no_grad():
            while not self.stop_event.is_set():
                if not self.input_queue.empty():
                    # Get audio chunk
                    audio = self.input_queue.get()
                    
                    # Apply input gain
                    if self.input_gain != 1.0:
                        audio = audio * self.input_gain
                    
                    # Convert to tensor [channels, samples]
                    audio_tensor = torch.from_numpy(audio).float().unsqueeze(0)
                    
                    # Enhance (returns tensor on CPU)
                    enhanced = enhance(self.model, self.df_state, audio_tensor, pad=False)
                    
                    # Convert back to numpy
                    enhanced_np = enhanced.squeeze().numpy()
                    
                    # Handle length mismatch (due to STFT processing)
                    if len(enhanced_np) < len(audio):
                        # Pad if output is shorter
                        enhanced_np = np.pad(enhanced_np, (0, len(audio) - len(enhanced_np)))
                    elif len(enhanced_np) > len(audio):
                        # Trim if output is longer
                        enhanced_np = enhanced_np[:len(audio)]
                    
                    # Put in output queue
                    self.output_queue.put(enhanced_np)
    
    def run(self):
        """Start real-time processing."""
        print("=" * 60)
        print("READY!")
        print("=" * 60)
        print()
        print("Instructions:")
        print("  1. Play dental drill/suction sounds from your speakers")
        print("  2. Speak into your microphone")
        print("  3. Listen to the enhanced audio in your headphones")
        print()
        print("  Press Ctrl+C to stop")
        print()
        print("Starting in 3 seconds...")
        print()
        
        import time
        time.sleep(3)
        
        print("▶ LIVE - Processing audio...")
        print()
        
        # Start processing thread
        from threading import Thread
        process_thread = Thread(target=self.process_audio, daemon=True)
        process_thread.start()
        
        try:
            # Start audio stream
            with sd.Stream(
                device=None,  # Use default device
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                channels=2,  # Stereo output
                dtype='float32',
                callback=self.audio_callback
            ):
                print("Audio stream active. Listening...")
                print()
                
                # Keep running until Ctrl+C
                while not self.stop_event.is_set():
                    time.sleep(0.1)
                    
        except KeyboardInterrupt:
            print()
            print("■ Stopped by user")
        finally:
            self.stop_event.set()
            process_thread.join(timeout=1.0)
            print()
            print("Goodbye!")


def main():
    parser = argparse.ArgumentParser(
        description="Real-time dental noise removal demo",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--model', '-m',
        type=str,
        default='/home/stas/Desktop/kill-drill/dental_model',
        help='Path to trained model directory'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to use for processing'
    )
    parser.add_argument(
        '--latency',
        type=float,
        default=0.1,
        help='Processing block duration in seconds (lower = less latency, higher CPU usage)'
    )
    parser.add_argument(
        '--gain',
        type=float,
        default=1.0,
        help='Input volume gain (multiplier)'
    )
    parser.add_argument(
        '--list-devices',
        action='store_true',
        help='List available audio devices and exit'
    )
    
    args = parser.parse_args()
    
    if args.list_devices:
        print("Available audio devices:")
        print(sd.query_devices())
        return
    
    # Create and run processor
    processor = RealtimeProcessor(
        model_path=args.model,
        device=args.device,
        block_duration=args.latency,
        input_gain=args.gain
    )
    processor.run()


if __name__ == '__main__':
    main()

