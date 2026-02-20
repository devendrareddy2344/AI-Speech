import pandas as pd
import json
import os
import requests
from tqdm import tqdm

FT_DATA_PATH = "../data/FT Data.xlsx"
DISFLUENCY_LIST_PATH = "../data/Speech Disfluencies List.xlsx"
OUTPUT_JSON = "../data/disfluency_segments.json"
OUTPUT_CSV = "../data/disfluency_dataset.csv"
DATA_DIR = "../data/raw_audio"

os.makedirs(DATA_DIR, exist_ok=True)


def load_disfluency_map(path):
    df = pd.read_excel(path)
    disfluency_map = {}
    
    # Iterate over columns (Types: Filled Pause, Repetition, etc.)
    for col in df.columns:
        # Get all non-null words in this column
        words = df[col].dropna().astype(str).tolist()
        for w in words:
            w = w.strip()
            if w:
                disfluency_map[w] = col  # Map word -> Type
                
    return disfluency_map


def download_file(url, save_path):
    if os.path.exists(save_path):
        return True
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            with open(save_path, "wb") as f:
                f.write(response.content)
            return True
    except:
        pass
    return False


def process_dataset():
    # Load metadata
    ft_df = pd.read_excel(FT_DATA_PATH)
    
    # Load disfluency dictionary
    disfluency_map = load_disfluency_map(DISFLUENCY_LIST_PATH)
    disfluency_words = set(disfluency_map.keys())
    
    results = []

    for _, row in tqdm(ft_df.iterrows(), total=len(ft_df), desc="Scanning disfluencies"):
        rec_id = str(row["recording_id"])
        trans_url = str(row["transcription_url_gcp"])
        
        if "joshtalks-data-collection" in trans_url:
            trans_url = trans_url.replace("joshtalks-data-collection/hq_data/hi", "upload_goai")
        elif "vakyansh-data" in trans_url:
             trans_url = trans_url.replace("vakyansh-data", "upload_goai")
        
        if not trans_url or "nan" in trans_url:
            continue
            
        trans_path = os.path.join(DATA_DIR, f"{rec_id}.json")
        
        if not download_file(trans_url, trans_path):
            continue
            
        try:
            with open(trans_path, "r", encoding="utf-8") as f:
                segments = json.load(f)
        except:
            continue
            
        # Iterate through segments in the transcription
        if isinstance(segments, list):
            for seg in segments:
                text = seg.get("text", "")
                words = text.split()
                
                # Check if any word in this segment is a disfluency
                found_disfluencies = []
                for w in words:
                    # Clean punctuation? Maybe. For now exact match or simple strip
                    w_clean = w.strip(".,-?!")
                    if w_clean in disfluency_words:
                        found_disfluencies.append((w_clean, disfluency_map[w_clean]))
                
                if found_disfluencies:
                    # We found disfluencies in this segment. 
                    # The instructions say "clip the audio as per the time stamp of that segment".
                    # So we allow multiple entries if multiple types found? 
                    # Or just one per segment? "For each segment where a disfluency is detected..."
                    # We will log each unique disfluency type found in the segment?
                    # Or just the segment itself.
                    # "Create a structured sheet ... that records each detected disfluency"
                    
                    for d_word, d_type in found_disfluencies:
                        results.append({
                            "recording_id": rec_id,
                            "start": seg.get("start"),
                            "end": seg.get("end"),
                            "disfluency_word": d_word,
                            "disfluency_type": d_type,
                            "text_segment": text,
                            "audio_clip_name": f"{rec_id}_{seg.get('start')}_{seg.get('end')}.wav"
                        })
                        
    # Save to JSON and CSV
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
        
    df_out = pd.DataFrame(results)
    if not df_out.empty:
        df_out.to_csv(OUTPUT_CSV, index=False)
        print(f"Saved {len(df_out)} disfluency segments to {OUTPUT_CSV}")
    else:
        print("No disfluencies found.")


if __name__ == "__main__":
    process_dataset()
