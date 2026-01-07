import os
import shutil

# --- CONFIGURATION ---
# Point this to the folder you extracted (matches your screenshot)
SOURCE_ROOT = "./dev-clean-2" 

# Point this to where you want the files to go
DEST_DIR = "./dataset_dental/speech"

def main():
    # 1. Ensure destination exists
    if not os.path.exists(DEST_DIR):
        os.makedirs(DEST_DIR)
        print(f"Created destination folder: {DEST_DIR}")

    print(f"Scanning for .flac files in '{SOURCE_ROOT}'...")
    
    count = 0
    errors = 0

    # 2. Walk through every subfolder recursively
    for root, dirs, files in os.walk(SOURCE_ROOT):
        for file in files:
            # Check for the correct extension
            if file.endswith(".flac"):
                source_path = os.path.join(root, file)
                dest_path = os.path.join(DEST_DIR, file)
                
                try:
                    # Move the file (Change to shutil.copy if you want to keep originals)
                    shutil.move(source_path, dest_path)
                    count += 1
                    
                    # Optional: Print progress every 100 files so you know it's working
                    if count % 100 == 0:
                        print(f"Moved {count} files...", end='\r')
                        
                except Exception as e:
                    print(f"\nError moving {file}: {e}")
                    errors += 1

    print(f"\n\n--- COMPLETE ---")
    print(f"Successfully moved {count} speech files to: {DEST_DIR}")
    if errors > 0:
        print(f"Encountered {errors} errors.")

    # Optional: Check for stray text files or empty folders to cleanup
    print("You can now safely delete the empty 'dev-clean-2' source folders.")

if __name__ == "__main__":
    main()