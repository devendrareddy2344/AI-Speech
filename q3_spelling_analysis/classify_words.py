import pandas as pd
import unicodedata
import re
import requests
import os

INPUT_FILE = "../data/Unique Words Data.xlsx"
OUTPUT_FILE = "../data/spelling_classification.xlsx"
DICT_URL = "https://raw.githubusercontent.com/anoopkrsur/spellchecker_hindi/master/hi.txt"
BACKUP_DICT_URL = "https://github.com/indic-ai/hindi-vocabulary/raw/master/hindi_vocab.txt"
DICT_PATH = "../data/hindi_vocab.txt"

def load_or_download_dict():
    def fetch(url):
        try:
            print(f"Downloading from {url}...")
            r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=10)
            if r.status_code == 200 and len(r.text) > 100:
                return r.text
        except: pass
        return None

    if os.path.exists(DICT_PATH) and os.path.getsize(DICT_PATH) > 100:
        with open(DICT_PATH, "r", encoding="utf-8") as f:
            return set(f.read().split())

    content = fetch(DICT_URL)
    if not content:
        content = fetch(BACKUP_DICT_URL)

    if content:
        with open(DICT_PATH, "w", encoding="utf-8") as f:
            f.write(content)
        return set(content.split())
    
    print("Failed to download dictionary from all sources.")
    return set()

def normalize(word):
    return unicodedata.normalize("NFKC", str(word).strip())

def is_english_or_number(word):
    # Check if contains Latin chars or digits
    return bool(re.search(r'[a-zA-Z0-9]', word))

def classify_words():
    print("Loading unique words...")
    try:
        df = pd.read_excel(INPUT_FILE)
    except Exception as e:
        print(f"Error reading input file: {e}")
        return

    words = df.iloc[:, 0].dropna().tolist()
    vocab = load_or_download_dict()
    
    print(f"Vocabulary size: {len(vocab)}")
    
    results = []
    
    for word in words:
        word_norm = normalize(word)
        
        # Heuristics
        if len(word_norm) <= 1:
            label = "incorrect" # Single chars usually noise
        elif is_english_or_number(word_norm):
            label = "correct" # As per instructions, English words are valid
        elif vocab and word_norm in vocab:
            label = "correct"
        elif vocab:
            # If we have a vocab and it's not in it, likely incorrect
            # But might be OOV. 
            # We will mark strict mismatch as incorrect for this assignment
            label = "incorrect"
        else:
            # No vocab available, assume correct if Devanagari > 1 char
            label = "correct"

        results.append([word, label])

    out_df = pd.DataFrame(results, columns=["word", "label"])
    out_df.to_excel(OUTPUT_FILE, index=False)
    print(f"Classification saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    classify_words()
