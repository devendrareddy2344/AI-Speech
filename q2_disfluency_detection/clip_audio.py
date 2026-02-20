import os
import json
import torchaudio

RAW_AUDIO_DIR = "../data/raw_audio"
SEGMENTED_DIR = "../data/segmented_audio"
SEGMENTS_FILE = "../data/disfluency_segments.json"

os.makedirs(SEGMENTED_DIR, exist_ok=True)

def clip_audio():
    with open(SEGMENTS_FILE, "r", encoding="utf-8") as f:
        segments = json.load(f)

    for idx, seg in enumerate(segments):
        recording_id = seg["recording_id"]
        start = seg["start"]
        end = seg["end"]

        audio_path = os.path.join(RAW_AUDIO_DIR, f"{recording_id}.wav")

        import soundfile as sf
        waveform_data, sr = sf.read(audio_path)
        # Convert to torch tensor and transpose to [channels, samples]
        import torch
        waveform = torch.FloatTensor(waveform_data).t()
        if len(waveform.shape) == 1:
            waveform = waveform.unsqueeze(0)

        start_sample = int(start * sr)
        end_sample = int(end * sr)

        clipped = waveform[:, start_sample:end_sample]

        if "audio_clip_name" in seg:
            out_name = seg["audio_clip_name"]
        else:
            out_name = f"{recording_id}_{idx}.wav"
            
        out_path = os.path.join(SEGMENTED_DIR, out_name)

        if not os.path.exists(out_path):
            sf.write(out_path, clipped.t().numpy(), sr)

    print("Audio clipping done.")


if __name__ == "__main__":
    clip_audio()
