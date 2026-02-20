import numpy as np
from collections import Counter


def tokenize(text):
    return text.strip().split()


def majority_vote(words):
    counter = Counter(words)
    most_common_word, count = counter.most_common(1)[0]
    return most_common_word, count
