import json
import pandas as pd
import os

SEGMENTS_FILE = "../data/disfluency_segments.json"
OUTPUT_CSV = "../data/disfluency_dataset.csv"

def generate_csv():
    with open(SEGMENTS_FILE, "r", encoding="utf-8") as f:
        segments = json.load(f)

    rows = []

    for idx, seg in enumerate(segments):
        clip_name = f"{seg['recording_id']}_{idx}.wav"

        rows.append({
            "recording_id": seg["recording_id"],
            "start": seg["start"],
            "end": seg["end"],
            "disfluency_type": seg["type"],
            "text": seg["text"],
            "audio_clip_file": clip_name
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)

    print("CSV created.")


if __name__ == "__main__":
    generate_csv()
