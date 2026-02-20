import pandas as pd
import unicodedata
import re

DIS_FILE = "../data/Speech_Disfluencies_List.xlsx"

df = pd.read_excel(DIS_FILE)
FILLERS = df.iloc[:,0].dropna().tolist()

def normalize(text):
    return unicodedata.normalize("NFKC", text.strip())

def detect_disfluency(text):
    text = normalize(text)

    # Check filler list
    for word in FILLERS:
        if word in text:
            return "filler"

    # Repetition
    words = text.split()
    for i in range(len(words)-1):
        if words[i] == words[i+1]:
            return "repetition"

    # Prolongation
    if re.search(r"(.)\1{2,}", text):
        return "prolongation"

    return None
