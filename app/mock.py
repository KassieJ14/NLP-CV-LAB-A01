"""Placeholder answers for mock mode (python start.py --mock).

Mock mode lets you click through the whole site without downloading any
model. Answers for the built-in examples are the real outputs from my
notebooks; anything you upload gets a clearly labelled placeholder.
Q7 needs no model, so it runs for real even in mock mode.
"""
import random
import time

from .imaging import q7_denoise
from .tasks_shared import diff_words

NOTE = "(mock mode: start without --mock to run the real model)"

CAPTIONS = {
    "beach_dog": ["a woman sitting on the beach with her dog", "a woman sitting in the sand with a dog",
                  "a woman sitting on the beach with a dog"],
    "cats_couch": ["two cats laying on a pink couch", "two cats sleeping on a pink blanket", "two cats laying on a couch"],
    "coffee": ["a cup of coffee on a wooden table", "a cup of coffee with a spoon on a saucer", "a cup of espresso on a table"],
    "cat_portrait": ["a close up of a cat's face", "a close up of a cat with green eyes", "a cat looking at the camera"],
    "shirt_blue": ["a man wearing a blue shirt and black pants", "a man in a blue shirt", "a blue shirt on a man"],
    "shirt_floral": ["a white shirt with black and white flowers on it", "a floral shirt on a hanger", "a white floral shirt"],
}
VQA = {
    "beach_dog": {"how many dogs are in the picture?": "1", "what is the woman doing?": "petting dog",
                  "where is this photo taken?": "at beach", "what color is the dog?": "tan", "is it daytime?": "yes"},
    "cats_couch": {"how many cats are there?": "2", "what are the cats lying on?": "couch",
                   "what color is the couch?": "pink", "are the cats sleeping?": "yes", "is there a remote control?": "yes"},
}
PRODUCTS = {
    "shirt_blue": ("shirt", 0.86, "blue", 0.76),
    "shirt_floral": ("shirt", 0.92, "grey", 0.29),
    "coffee": ("mug", 0.81, "brown", 0.44),
}
FR = {
    "Good morning, how are you today?": "Bonjour, comment allez-vous aujourd'hui ?",
    "The weather is beautiful and we are going to the beach.": "Il fait beau et nous allons à la plage.",
    "Machine translation has improved a lot with neural networks.": "La traduction automatique s'est beaucoup améliorée avec les réseaux neuronaux.",
    "Where is the nearest train station?": "Où est la gare la plus proche ?",
}
GRAMMAR = {
    "She don't knows nothing about what's happening in the office.": "She doesn't know anything about what's happening in the office.",
    "This sentences, has bads grammar and spelling!": "This sentence has bad grammar and spelling!",
    "I am enjoys, writtings articles ons AI.": "I enjoy writing articles on AI.",
    "He are moving here.": "He is moving here.",
    "Cat drinked milk": "Cat drank milk.",
}
EMOTIONS = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def _sleep():
    time.sleep(0.6 + random.random() * 0.6)


def run(q, f, img):
    _sleep()
    ex = f.get("example") or ""
    out = FUNCS[q](f, img, ex)
    out["seconds"] = 0.7
    out["mock"] = True
    return out


def q1(f, img, ex):
    caps = CAPTIONS.get(ex, [f"a photo {NOTE}"])
    prompt = (f.get("prompt") or "").strip() or None
    if prompt:
        caps = [prompt + " " + caps[0].removeprefix("a ")] + caps[1:]
    if f.get("decoding") == "greedy":
        caps = caps[:1]
    return {"caption": caps[0], "alternatives": caps[1:], "prompt": prompt}


def q2(f, img, ex):
    lines = [ln.strip() for ln in (f.get("text") or "").splitlines() if ln.strip()][:12]
    if not lines:
        raise ValueError("Type at least one English sentence.")
    return {"pairs": [{"en": l, "fr": FR.get(l, f"[traduction] {l} {NOTE}")} for l in lines], "beams": int(f.get("beams", 4))}


def q3(f, img, ex):
    text = (f.get("text") or "").strip()
    if len(text.split()) < 30:
        raise ValueError("Paste at least 30 words so there is something to summarise.")
    first = text.split(". ")
    summary = ". ".join(first[:2]).strip()
    if not summary.endswith("."):
        summary += "."
    summary += " " + NOTE
    return {"summary": summary, "words_in": len(text.split()), "words_out": len(summary.split()), "chunks": 1,
            "tokens_in": int(len(text.split()) * 1.3)}


def q4(f, img, ex):
    ctx = (f.get("context") or "").strip()
    q = (f.get("question") or "").strip()
    if not ctx or not q:
        raise ValueError("Give both a passage and a question.")
    known = {"nations": "nine", "basin": "7,000,000 square kilometres", "percentage": "60%",
             "another name": "Amazonia", "which country": "Brazil", "library": "Transformers",
             "platform": "the Hub", "frameworks": "PyTorch, TensorFlow and JAX"}
    ans = next((v for k, v in known.items() if k in q.lower() and v in ctx), None)
    if ans is None:
        words = ctx.split()
        ans = " ".join(words[:3])
    start = ctx.find(ans)
    return {"answer": ans, "score": 0.91, "start": start, "end": start + len(ans), "windows": 1}


def q5(f, img, ex):
    import re
    text = (f.get("text") or "").strip()
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if not sentences:
        raise ValueError("Type a sentence to check.")
    res = []
    for s in sentences:
        fixed = GRAMMAR.get(s, s)
        tokens, edits = diff_words(s, fixed)
        res.append({"original": s, "corrected": fixed, "tokens": tokens, "edits": edits})
    return {"sentences": res, "errors": sum(len(r["edits"]) for r in res)}


def q6(f, img, ex):
    text = (f.get("text") or "").lower()
    if not text.strip():
        raise ValueError("Type a sentence to classify.")
    cues = {"joy": ["happy", "great", "glad"], "sadness": ["cry", "sad", "falling apart"], "fear": ["scared", "afraid", "dark"],
            "anger": ["dare", "furious", "angry"], "love": ["adore", "love"], "surprise": ["wow", "surprised", "shocked"]}
    top = next((k for k, ws in cues.items() if any(w in text for w in ws)), "joy")
    probs = {e: 0.01 for e in EMOTIONS}
    probs[top] = 0.92
    probs["joy" if top != "joy" else "love"] = 0.03
    ranked = sorted(probs.items(), key=lambda x: -x[1])
    return {"probs": [{"label": l, "p": p} for l, p in ranked], "top": top,
            "metrics": {"accuracy": 0.912, "macro_f1": 0.871, "mode": "quick (mock)"}}


def q7(f, img, ex):
    return q7_denoise(img, f)


def q11(f, img, ex):
    q = (f.get("question") or "").strip()
    if not q:
        raise ValueError("Ask a question about the image.")
    ans = VQA.get(ex, {}).get(q.lower(), "yes" if q.lower().startswith(("is", "are", "does", "do")) else f"something {NOTE}")
    return {"question": q, "answer": ans}


def q14(f, img, ex):
    cat, cp, col, kp = PRODUCTS.get(ex, ("bag", 0.42, "black", 0.38))
    cap = CAPTIONS.get(ex, [f"a product on a plain background {NOTE}"])[0]
    return {"category": [{"label": cat, "p": cp}, {"label": "jacket", "p": round((1 - cp) * 0.6, 3)}, {"label": "bag", "p": round((1 - cp) * 0.2, 3)}],
            "color": [{"label": col, "p": kp}, {"label": "white", "p": round((1 - kp) * 0.5, 3)}, {"label": "grey", "p": round((1 - kp) * 0.3, 3)}],
            "caption": cap, "prompted": f"a product photo of a {col} {cat}",
            "description": f"This is a {col} {cat}. {cap.capitalize()}. Detected with {cp:.0%} confidence for the category and {kp:.0%} for the colour."}


def q15(f, img, ex):
    text = (f.get("text") or "").lower()
    if not text.strip():
        raise ValueError("Write the caption of the post.")
    if any(w in text for w in ["furious", "ugh", "hate", "destroyed", "sad"]):
        pt = [0.934, 0.056, 0.009]
    elif any(w in text for w in ["wonderful", "love", "best", "happy", "great"]):
        pt = [0.004, 0.007, 0.989]
    else:
        pt = [0.017, 0.808, 0.175]
    pi = {"beach_dog": [0.101, 0.633, 0.266], "cats_couch": [0.287, 0.619, 0.094]}.get(ex, [0.2, 0.5, 0.3])
    return {"labels": ["negative", "neutral", "positive"], "text": pt, "image": pi}


FUNCS = {1: q1, 2: q2, 3: q3, 4: q4, 5: q5, 6: q6, 7: q7, 11: q11, 14: q14, 15: q15}
