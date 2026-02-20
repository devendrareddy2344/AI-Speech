import pandas as pd
from collections import Counter
import re

INPUT_FILE = "../data/Question 4.xlsx"
OUTPUT_FILE = "../data/lattice_results.xlsx"

def edit_distance(ref, hyp):
    # Standard DP for Levenshtein distance on words
    m, n = len(ref), len(hyp)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1): dp[i][0] = i
    for j in range(n + 1): dp[0][j] = j
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1,      # deletion
                           dp[i][j - 1] + 1,      # insertion
                           dp[i - 1][j - 1] + cost) # substitution
            
    return dp[m][n]

def compute_wer(ref_text, hyp_text):
    ref_words = str(ref_text).split()
    hyp_words = str(hyp_text).split()
    
    if not ref_words:
        return 0.0 if not hyp_words else 1.0 # arbitrary if empty ref
        
    dist = edit_distance(ref_words, hyp_words)
    return dist / len(ref_words)

def majority_vote(words):
    if not words:
        return ""
    # Filter out empty strings or nan
    valid_words = [w for w in words if isinstance(w, str) and w.strip()]
    if not valid_words:
        return ""
    return Counter(valid_words).most_common(1)[0][0]

def process_lattice():
    try:
        df = pd.read_excel(INPUT_FILE)
    except Exception as e:
        print(f"Error reading file {INPUT_FILE}: {e}")
        return

    # Identify model columns dynamically (usually contain 'Model')
    # and Reference column (usually 'Human' or 'Ref')
    model_cols = [c for c in df.columns if "Model" in str(c)]
    ref_col = next((c for c in df.columns if "Human" in str(c) or "Ref" in str(c)), None)
    
    if not ref_col or not model_cols:
        print(f"Could not identify columns. Found: {df.columns.tolist()}")
        return

    print(f"Using Reference Column: {ref_col}")
    print(f"Using Model Columns: {model_cols}")

    results = []

    for idx, row in df.iterrows():
        reference = str(row[ref_col])
        models = [str(row[c]) for c in model_cols]
        
        # 1. Tokenize all model outputs
        tokens_list = [m.split() for m in models]
        
        # 2. Simple Alignment (Padding to max length)
        # Note: A real implementation would use ROVER or MSA (Multiple Sequence Alignment)
        max_len = max((len(t) for t in tokens_list), default=0)
        
        consensus_tokens = []
        for i in range(max_len):
            words_at_pos = []
            for t in tokens_list:
                if i < len(t):
                    words_at_pos.append(t[i])
                else:
                    words_at_pos.append("") # Pad with empty
            
            # Majority vote including gaps? usually gaps are epsilon.
            # Here we just take majority of actual words
            vote = majority_vote(words_at_pos)
            if vote:
                consensus_tokens.append(vote)
        
        consensus_text = " ".join(consensus_tokens)
        
        # 3. Calculate WER for each model and the Consensus
        row_res = {"Reference": reference, "Consensus": consensus_text}
        
        # WER for Consensus
        row_res["Consensus_WER"] = compute_wer(reference, consensus_text)
        
        # WER for Individual Models
        for i, m_col in enumerate(model_cols):
            model_text = models[i]
            wer = compute_wer(reference, model_text)
            row_res[f"{m_col}_WER"] = wer
            
        results.append(row_res)

    out_df = pd.DataFrame(results)
    out_df.to_excel(OUTPUT_FILE, index=False)
    print(f"Lattice evaluation complete. Results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    process_lattice()
