import unicodedata
import re
import Levenshtein

def normalize_word(word):
    word = unicodedata.normalize("NFKC", word)
    word = word.strip()
    return word


def is_noise(word):
    # Remove numbers, special chars
    if re.search(r"[0-9]", word):
        return True
    if len(word) <= 1:
        return True
    return False


def is_devanagari(word):
    return bool(re.match(r"^[\u0900-\u097F]+$", word))


def get_edit_distance(word, dictionary_set):
    min_distance = float("inf")
    closest_word = None

    for dict_word in dictionary_set:
        dist = Levenshtein.distance(word, dict_word)
        if dist < min_distance:
            min_distance = dist
            closest_word = dict_word

    return min_distance, closest_word
