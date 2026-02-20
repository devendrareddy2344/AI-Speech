# AI Speech Assignment - Hindi ASR Pipeline

This repository contains a comprehensive pipeline for Hindi Automatic Speech Recognition (ASR), spanning from model fine-tuning and evaluation to advanced audio processing and linguistic analysis.

---

## 🏗️ Project Structure

```text
AI_Speech_Assignment/
├── data/                      # Input tables and shared storage
│   ├── raw_audio/             # Downloaded .wav files
│   ├── processed/             # Hugging Face dataset for Whisper
│   ├── segmented_audio/       # Clipped audio segments (Task 2)
│   └── ...                    # Input Excel sheets and generated results
├── q1_asr_finetuning/         # Whisper Fine-tuning Module
│   ├── preprocess.py          # Data downloading and HF Dataset creation
│   ├── train_whisper.py       # Fine-tuning script for Whisper-Small
│   └── evaluate.py            # Baseline vs. Fine-tuned WER evaluation
├── q2_disfluency_detection/   # Audio & Transcript Processing
│   ├── detect_disfluency.py   # Pattern matching for repetitions/fillers
│   ├── clip_audio.py          # Precise audio clipping using timestamps
│   └── utils.py               # Text normalization helpers
├── q3_spelling_analysis/      # Linguistic Quality Check
│   ├── classify_words.py      # Dictionary-based spelling classification
│   └── utils.py               # Levenshtein distance and noise filtering
├── q4_lattice_wer/            # Multi-Model Consensus System
│   ├── smart_wer.py           # Lattice-based majority voting for transcriptions
│   └── lattice_builder.py     # Alignment logic for consensus
├── requirements.txt           # Dependency list (vetted for Windows)
└── README.md
```

---

## 🚀 Step-by-Step Execution Guide

### 1. Environment Initialization
First, create and activate a virtual environment to ensure dependency isolation.
```powershell
# Create venv
python -m venv venv

# Activate venv
.\venv\Scripts\Activate

# Install dependencies
pip install -r requirements.txt
```

### 🐳 1b. Docker Alternative (Recommended for Reproducibility)
To avoid manual dependency conflicts and ensure `ffmpeg` is properly configured:
```bash
# Build the Docker image
docker build -t hindi-asr-app .

# Run a specific module (e.g., Task 4 Consensus)
docker run hindi-asr-app python q4_lattice_wer/smart_wer.py

# Run interactively
docker run -it hindi-asr-app /bin/bash
```


### 2. Task 1: ASR Fine-tuning (Whisper-Small)
This task focuses on adapting OpenAI's Whisper model to Hindi conversational data.
1.  **Preprocessing**: Downloads audio files from GCP URLs provided in `FT Data.xlsx` and creates a local Hugging Face dataset.
    ```powershell
    cd q1_asr_finetuning
    python preprocess.py
    ```
2.  **Training**: Fine-tunes the model on the processed dataset.
    ```powershell
    python train_whisper.py
    ```
3.  **Evaluation**: Compares the Word Error Rate (WER) of the base model vs. your fine-tuned model.
    ```powershell
    python eval_model.py
    ```

### 3. Task 2: Disfluency Detection & Audio Clipping
Identifies linguistic "noise" (fillers like 'um', repetitions like 'kya kya') and extracts them as standalone audio clips.
1.  **Scanning**: Scans `FT Data.xlsx` transcripts against a known disfluency list.
    ```powershell
    cd ../q2_disfluency_detection
    python detect_disfluency.py
    ```
2.  **Clipping**: Takes the detected timestamps and cuts the `raw_audio` files into precise segments.
    ```powershell
    python clip_audio.py
    ```
    *Note: This script has been optimized to work on Windows without requiring torchaudio-ffmpeg backends.*

### 4. Task 3: Hindi Spelling Analysis
Analyzes a list of unique words to determine if they are correctly spelled or contain errors/noise.
1.  **Classification**: Uses a Hindi dictionary and Levenshtein distance to label words as `Correct` or `Incorrect`.
    ```powershell
    cd ../q3_spelling_analysis
    python classify_words.py
    ```
    *Output: `data/spelling_classification.xlsx` with a new 'Label' column.*

### 5. Task 4: Smart WER (Lattice Consensus)
Improves ASR accuracy by combining results from 6 different models through majority voting.
1.  **Consensus**: Aligns model outputs and picks the most frequent word at each position (Consensus logic).
    ```powershell
    cd ../q4_lattice_wer
    python smart_wer.py
    ```
    *Output: `data/lattice_results.xlsx` comparing individual model WERs against the unified Consensus WER.*

---

## 🛠️ Technical Fixes & Notes
- **Protobuf Conflict**: High versions of Protobuf cause `ImportError` in TensorFlow. The project is locked to `protobuf==3.20.3` for stability.
- **Audio Loading**: `torchaudio.load` often fails on Windows due to backend missing (ffmpeg/sox). The scripts have been updated to use `soundfile` as a fallback.
- **Path Handling**: Always run scripts from within their specific subdirectories (`cd qX_...`) to ensure relative paths to the `data/` folder resolve correctly.
