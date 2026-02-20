def load_dictionary(path):
    with open(path, "r", encoding="utf-8") as f:
        words = f.readlines()

    words = [w.strip() for w in words]
    return set(words)


if __name__ == "__main__":
    dictionary = load_dictionary("../data/hindi_dictionary.txt")
    print("Dictionary loaded. Total words:", len(dictionary))
