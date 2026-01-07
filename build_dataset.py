import os
import yt_dlp
import librosa
import soundfile as sf
import numpy as np

# --- CONFIGURATION ---
DATASET_ROOT = "./dataset_dental"
SAMPLE_RATE = 48000
CHUNK_DURATION = 10.0  # Seconds per chunk
MAX_DURATION_PER_FILE = 1200  # Cap each video at 20 mins (1200 sec) to save RAM/Time

# Just the URLs now (No timestamps needed)
DRILL_SOURCES = [
    "https://youtu.be/YwW9FRT4aL4?si=_Bfn9hN5i0Ox6a8g", # Dental Drill Sound Effect 1 hour
    "https://youtu.be/OXl7BubjOmw?si=M-8ADouVQN5BsjUN", # 3 hours dental suction
    "https://youtu.be/Oz6LQPUIub8?si=QOfDTrNc0QuIBGDH", # Dental Suction Noise
]

# --- FUNCTIONS ---

def download_audio(url, output_path):
    """Downloads audio from YouTube using yt-dlp."""
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': output_path,
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'wav',
            'preferredquality': '192',
        }],
        'quiet': True,
        'no_warnings': True, # Suppress the Scary Warnings
        'ignoreerrors': True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    return output_path + ".wav"

def process_audio(file_path, output_dir, prefix):
    """Loads, cleans, and chunks the audio with a safety cap."""
    print(f"Processing: {file_path}...")
    
    try:
        # 1. Load and Resample (With Duration Cap to prevent RAM Crash)
        # We only load the first MAX_DURATION_PER_FILE seconds
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True, duration=MAX_DURATION_PER_FILE)
        
        # 2. Remove Silence (Energy based)
        # top_db=20 means "cut anything that is 20dB quieter than the peak"
        intervals = librosa.effects.split(y, top_db=20)
        y_clean = np.concatenate([y[start:end] for start, end in intervals])
        
        # 3. Slice into Chunks
        chunk_samples = int(CHUNK_DURATION * sr)
        total_chunks = len(y_clean) // chunk_samples
        
        if total_chunks == 0:
            print(f"Warning: {file_path} was too short or too silent.")
            return

        for i in range(total_chunks):
            chunk = y_clean[i*chunk_samples : (i+1)*chunk_samples]
            
            # Save chunk
            out_name = f"{prefix}_{i:03d}.wav"
            out_path = os.path.join(output_dir, out_name)
            sf.write(out_path, chunk, sr)
            
        print(f"-> Created {total_chunks} chunks in {output_dir}")
        
    except Exception as e:
        print(f"Error processing audio: {e}")
    finally:
        # Always clean up the large WAV file
        if os.path.exists(file_path):
            os.remove(file_path)

# --- MAIN EXECUTION ---

def main():
    # 1. Setup Folders
    noise_dir = os.path.join(DATASET_ROOT, "noise")
    os.makedirs(noise_dir, exist_ok=True)

    print(f"--- Building Dental Noise Dataset ---")
    print(f"Note: Capping each file at {MAX_DURATION_PER_FILE/60} minutes to prevent OOM.\n")
    
    # 2. Process Drills
    for idx, url in enumerate(DRILL_SOURCES):
        temp_file = f"temp_drill_{idx}"
        try:
            print(f"Downloading: {url}")
            wav_path = download_audio(url, temp_file)
            
            if os.path.exists(wav_path):
                process_audio(wav_path, noise_dir, f"drill_{idx}")
            else:
                print(f"Failed to download {url}")
                
        except Exception as e:
            print(f"Critical error on {url}: {e}")

    print("\n--- noise/ folder ready! ---")

if __name__ == "__main__":
    main()