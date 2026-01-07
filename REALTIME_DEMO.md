# Real-time Dental Noise Removal Demo

Test your trained model in real-time! This lets you hear the noise removal as it happens.

## Quick Start

### 1. Install Dependencies

```bash
cd /home/stas/Desktop/kill-drill
./setup_demo.sh
```

Or manually:
```bash
pip install sounddevice
sudo apt install portaudio19-dev  # Ubuntu/Debian
```

### 2. Run the Demo

```bash
python realtime_demo.py
```

### 3. Test It!

1. **Put on your headphones** (plugged into laptop)
2. **Play dental drill/suction sounds** from your laptop speakers
   - YouTube videos of dental procedures
   - Your original noise samples
3. **Speak into your microphone**
4. **Listen in your headphones** - you should hear your voice clearly with dental noise removed!

## Usage

```bash
# Basic usage (uses GPU automatically)
python realtime_demo.py

# Specify model path
python realtime_demo.py --model /path/to/dental_model

# Lower latency (more responsive, higher CPU usage)
python realtime_demo.py --latency 0.05

# Use CPU instead of GPU
python realtime_demo.py --device cpu

# List available audio devices
python realtime_demo.py --list-devices
```

## Configuration

### Latency Adjustment

The `--latency` parameter controls the processing block size:

| Latency | Description | When to use |
|---------|-------------|-------------|
| 0.05 | 50ms - Very responsive | If you notice audio delay |
| 0.1 (default) | 100ms - Balanced | Good starting point |
| 0.2 | 200ms - More buffering | If audio is choppy |

### Device Selection

If you have multiple audio devices:

```bash
# List devices
python realtime_demo.py --list-devices

# Output will show something like:
#   0 Built-in Microphone, Core Audio (2 in, 0 out)
#   1 Built-in Output, Core Audio (0 in, 2 out)
#   2 USB Headset, Core Audio (1 in, 2 out)
```

To use a specific device, modify the script's `sd.Stream(device=...)` parameter.

## Troubleshooting

### "No module named 'sounddevice'"

Install it:
```bash
pip install sounddevice
```

### "PortAudio library not found"

Install the system library:
```bash
# Ubuntu/Debian
sudo apt install portaudio19-dev

# Or via conda
conda install portaudio -c conda-forge
```

### Audio is choppy or stuttering

1. **Increase latency**:
   ```bash
   python realtime_demo.py --latency 0.2
   ```

2. **Use GPU**: Make sure CUDA is working
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```

3. **Close other applications** using audio/GPU

### High CPU usage

- Normal for real-time processing
- Use GPU instead: `--device cuda` (default)
- Increase latency: `--latency 0.2`

### Audio delay / echo

- Lower the latency: `--latency 0.05`
- Check your audio settings for any system-level buffering
- Disable any audio effects/enhancements in your OS

### No audio output

1. Check default audio device:
   ```bash
   python realtime_demo.py --list-devices
   ```

2. Make sure headphones are plugged in and selected in system settings

3. Test with other apps (e.g., play a YouTube video)

## How It Works

1. **Capture**: Records audio from your microphone (48kHz)
2. **Process**: Runs audio through your trained DeepFilterNet model
3. **Output**: Plays enhanced audio through headphones

The processing happens in ~50-200ms blocks (configurable), giving you near real-time feedback.

## Performance Expectations

On your RTX Ada 1000:
- **GPU mode**: ~2-5% GPU usage, very low latency
- **CPU mode**: ~30-50% CPU usage, slightly higher latency

## Testing Tips

### Good Test Scenarios

1. **Solo speech**: Speak without noise (should sound natural)
2. **Dental noise only**: Play drill sounds without speaking (should be silent/quiet)
3. **Speech + noise**: Speak while playing dental sounds (voice should be clear, noise removed)
4. **Different volumes**: Test with quiet and loud dental noises
5. **Multiple speakers**: Have someone else speak to test voice preservation

### What to Listen For

✓ **Good signs**:
- Clear voice/speech
- Dental drill/suction noise reduced/removed
- Natural sounding (no robotic artifacts)

⚠ **Potential issues**:
- Voice sounds muffled → Model might be too aggressive
- Some noise remains → Model needs more training or data
- Artifacts/distortion → Try adjusting model post-filter settings

## Advanced: Adjust Model Settings

If the noise removal is too aggressive or not enough, you can adjust the post-filter in the script:

```python
# In realtime_demo.py, modify the init_df call:
self.model, self.df_state, _ = init_df(
    model_path, 
    post_filter=True  # Try False if voice is too muffled
)
```

## Next Steps

Once you're happy with the real-time results:

1. **Record demo videos** showing the noise removal
2. **Test with real dental equipment** if available
3. **Fine-tune further** if needed with more specific noise samples
4. **Deploy to target device** (e.g., Raspberry Pi, custom hardware)

Enjoy your dental noise removal system! 🦷🔇

