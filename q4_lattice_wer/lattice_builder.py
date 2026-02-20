from utils import tokenize, majority_vote


def align_sequences(model_outputs):
    """
    Simple padding alignment.
    For real research use dynamic programming.
    """

    tokenized = [tokenize(m) for m in model_outputs]

    max_len = max(len(t) for t in tokenized)

    aligned = []

    for tokens in tokenized:
        padded = tokens + ["<eps>"] * (max_len - len(tokens))
        aligned.append(padded)

    return aligned


def build_lattice(model_outputs, reference):
    aligned_models = align_sequences(model_outputs)
    ref_tokens = tokenize(reference)

    max_len = len(aligned_models[0])

    consensus = []

    for i in range(max_len):
        words_at_pos = [model[i] for model in aligned_models]

        word, count = majority_vote(words_at_pos)

        # If majority agreement >=3 trust models
        if count >= 3:
            consensus.append(word)
        else:
            # fallback to reference if exists
            if i < len(ref_tokens):
                consensus.append(ref_tokens[i])
            else:
                consensus.append(word)

    return " ".join([w for w in consensus if w != "<eps>"])
