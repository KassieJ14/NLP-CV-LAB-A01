"""Torch-free helpers used by both the real and the mock runners."""
import difflib

ERROR_TYPES = {"replace": "wrong word", "delete": "extra word", "insert": "missing word"}


def diff_words(original, corrected):
    """Q5 error detection: align the two word sequences and read off every change."""
    o, c = original.split(), corrected.split()
    tokens, edits = [], []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, o, c).get_opcodes():
        if tag == "equal":
            tokens.append({"t": "eq", "text": " ".join(o[i1:i2])})
            continue
        if i2 > i1:
            tokens.append({"t": "del", "text": " ".join(o[i1:i2])})
        if j2 > j1:
            tokens.append({"t": "ins", "text": " ".join(c[j1:j2])})
        edits.append({"type": ERROR_TYPES[tag], "original": " ".join(o[i1:i2]), "suggestion": " ".join(c[j1:j2])})
    return tokens, edits
