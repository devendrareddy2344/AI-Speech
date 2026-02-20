import os
import json
import requests
import pandas as pd
import librosa
import soundfile as sf
from datasets import Dataset
from tqdm import tqdm

DATA_DIR = "../data/raw_audio"
PROCESSED_DIR = "../data/processed"
METADATA_FILE = "../data/FT Data.xlsx"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)


def download_file(url, save_path):
    try:
        if os.path.exists(save_path) and os.path.getsize(save_path) > 0:
            return True
            
        print(f"Downloading {url}...")
        response = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=30)
        response.raise_for_status()
        with open(save_path, "wb") as f:
            f.write(response.content)
        return True
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        return False


from datasets import Audio

def build_dataset(metadata_path):
    # ... (existing setup code) ...
    
    # Load metadata from Excel
    print(f"Reading metadata from {metadata_path}")
    try:
        df = pd.read_excel(metadata_path)
    except Exception as e:
        print(f"Error reading Excel file: {e}")
        return
    
    data = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing files"):
        # ... (existing URL fix logic) ...
        audio_url = str(row.get("rec_url_gcp"))
        transcription_url = str(row.get("transcription_url_gcp"))
        
        if "joshtalks-data-collection" in audio_url:
            audio_url = audio_url.replace("joshtalks-data-collection/hq_data/hi", "upload_goai")
        elif "vakyansh-data" in audio_url:
             audio_url = audio_url.replace("vakyansh-data", "upload_goai")
             
        if "joshtalks-data-collection" in transcription_url:
            transcription_url = transcription_url.replace("joshtalks-data-collection/hq_data/hi", "upload_goai")
        elif "vakyansh-data" in transcription_url:
             transcription_url = transcription_url.replace("vakyansh-data", "upload_goai")

        recording_id = str(row.get("recording_id"))

        if not audio_url or not transcription_url or "nan" in audio_url:
            continue

        audio_path = os.path.join(DATA_DIR, f"{recording_id}.wav")
        transcription_path = os.path.join(DATA_DIR, f"{recording_id}.json")

        # Download files
        if not download_file(audio_url, audio_path):
            continue
        
        if not download_file(transcription_url, transcription_path):
            continue

        # Load transcription
        full_text = ""
        try:
            with open(transcription_path, "r", encoding="utf-8") as tf:
                segments = json.load(tf)
                if isinstance(segments, list):
                    full_text = " ".join([seg.get("text", "") for seg in segments]).strip()
                elif isinstance(segments, dict):
                    full_text = segments.get("text", "")
        except Exception as e:
            tqdm.write(f"Error reading transcription {transcription_path}: {e}")
            continue

        if not full_text:
            continue

        # Store PATH, not array
        data.append({
            "audio": audio_path, 
            "text": full_text
        })

    if data:
        # Create dataset with Audio feature for on-the-fly loading
        dataset = Dataset.from_list(data)
        dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
        dataset.save_to_disk(PROCESSED_DIR)
        print(f"Dataset processing complete. Saved {len(data)} examples.")
    else:
        print("No valid data found.")


if __name__ == "__main__":
    build_dataset(METADATA_FILE)
