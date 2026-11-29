"""The real model code behind each interactive question.

Each runner mirrors the matching notebook in /notebooks, wrapped so the
website can call it with the user's input.
"""
import re
import time

import numpy as np
import torch

from . import registry
from .imaging import q7_denoise, shrink
from .tasks_shared import diff_words
from .loaders import DEVICE

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _sentences(text, limit=12):
    parts = []
    for line in text.splitlines():
        parts += [s.strip() for s in SENT_SPLIT.split(line.strip()) if s.strip()]
    return parts[:limit]


# ------------------------------------------------------------------ Q1
@torch.no_grad()
def q1(f, img):
    m = registry.get("blip_caption")
    proc, model = m["proc"], m["model"]
    img = shrink(img, 768)
    prompt = (f.get("prompt") or "").strip() or None
    inputs = (proc(img, prompt, return_tensors="pt") if prompt else proc(img, return_tensors="pt")).to(DEVICE)
    if f.get("decoding") == "greedy":
        out = model.generate(**inputs, max_new_tokens=30)
        caps = [proc.decode(out[0], skip_special_tokens=True)]
    else:
        out = model.generate(**inputs, max_new_tokens=30, num_beams=5, num_return_sequences=3)
        caps = []
        for o in out:
            c = proc.decode(o, skip_special_tokens=True)
            if c not in caps:
                caps.append(c)
    return {"caption": caps[0], "alternatives": caps[1:], "prompt": prompt}


# ------------------------------------------------------------------ Q2
@torch.no_grad()
def q2(f, img=None):
    m = registry.get("marian_en_fr")
    tok, model = m["tok"], m["model"]
    beams = int(f.get("beams", 4) or 4)
    lines = [ln.strip() for ln in (f.get("text") or "").splitlines() if ln.strip()][:12]
    if not lines:
        raise ValueError("Type at least one English sentence.")
    enc = tok(lines, return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
    out = model.generate(**enc, num_beams=beams, max_length=128)
    fr = tok.batch_decode(out, skip_special_tokens=True)
    return {"pairs": [{"en": e, "fr": t} for e, t in zip(lines, fr)], "beams": beams}


# ------------------------------------------------------------------ Q3
LENGTHS = {"short": (20, 60), "medium": (30, 110), "long": (60, 180)}


@torch.no_grad()
def _summarize(text, tok, model, max_length, min_length):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=1024).to(DEVICE)
    out = model.generate(**enc, max_length=max_length, min_length=min_length,
                         num_beams=4, length_penalty=2.0, early_stopping=True)
    return tok.decode(out[0], skip_special_tokens=True)


def q3(f, img=None):
    m = registry.get("bart_cnn")
    tok, model = m["tok"], m["model"]
    text = (f.get("text") or "").strip()
    if len(text.split()) < 30:
        raise ValueError("Paste at least 30 words so there is something to summarise.")
    lo, hi = LENGTHS.get(f.get("length", "medium"), LENGTHS["medium"])
    ids = tok(text, add_special_tokens=False)["input_ids"]
    chunks = [tok.decode(ids[i:i + 900]) for i in range(0, len(ids), 900)]
    if len(chunks) == 1:
        summary = _summarize(text, tok, model, hi, lo)
    else:   # long input: summarise each chunk, then summarise the summaries
        partial = [_summarize(c, tok, model, 120, 30) for c in chunks]
        summary = _summarize(" ".join(partial), tok, model, hi, lo)
    return {"summary": summary, "words_in": len(text.split()), "words_out": len(summary.split()),
            "chunks": len(chunks), "tokens_in": len(ids)}


# ------------------------------------------------------------------ Q4
@torch.no_grad()
def q4(f, img=None):
    m = registry.get("distilbert_squad")
    tok, model = m["tok"], m["model"]
    question = (f.get("question") or "").strip()
    context = (f.get("context") or "").strip()
    if not question or not context:
        raise ValueError("Give both a passage and a question.")
    enc = tok(question, context, truncation="only_second", max_length=384, stride=128,
              return_overflowing_tokens=True, return_offsets_mapping=True, padding=True, return_tensors="pt")
    offsets = enc.pop("offset_mapping").numpy()
    enc.pop("overflow_to_sample_mapping", None)
    seq_ids = [enc.sequence_ids(i) for i in range(len(offsets))]
    out = model(**{k: v.to(DEVICE) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")})
    start_logits, end_logits = out.start_logits.cpu().numpy(), out.end_logits.cpu().numpy()

    best = {"answer": "", "score": 0.0, "start": -1, "end": -1}
    for w in range(len(offsets)):
        s_log, e_log = start_logits[w], end_logits[w]
        s_prob = np.exp(s_log - s_log.max()); s_prob /= s_prob.sum()
        e_prob = np.exp(e_log - e_log.max()); e_prob /= e_prob.sum()
        in_ctx = np.array([sid == 1 for sid in seq_ids[w]])
        for s in np.argsort(s_log)[::-1][:20]:
            for e in np.argsort(e_log)[::-1][:20]:
                if not (in_ctx[s] and in_ctx[e]) or e < s or e - s + 1 > 30:
                    continue
                score = float(s_prob[s] * e_prob[e])
                if score > best["score"]:
                    cs, ce = int(offsets[w][s][0]), int(offsets[w][e][1])
                    best = {"answer": context[cs:ce], "score": score, "start": cs, "end": ce}
    best["windows"] = len(offsets)
    return best


# ------------------------------------------------------------------ Q5
@torch.no_grad()
def _correct(sentence, tok, model):
    batch = tok([sentence], truncation=True, padding="max_length", max_length=64, return_tensors="pt").to(DEVICE)
    out = model.generate(**batch, max_length=64, num_beams=5)
    return tok.batch_decode(out, skip_special_tokens=True)[0]


def q5(f, img=None):
    m = registry.get("t5_grammar")
    sentences = _sentences(f.get("text") or "")
    if not sentences:
        raise ValueError("Type a sentence to check.")
    results = []
    for s in sentences:
        fixed = _correct(s, m["tok"], m["model"])
        tokens, edits = diff_words(s, fixed)
        results.append({"original": s, "corrected": fixed, "tokens": tokens, "edits": edits})
    return {"sentences": results, "errors": sum(len(r["edits"]) for r in results)}


# ------------------------------------------------------------------ Q6
@torch.no_grad()
def q6(f, img=None):
    m = registry.get("emotion")
    tok, model = m["tok"], m["model"]
    text = (f.get("text") or "").strip()
    if not text:
        raise ValueError("Type a sentence to classify.")
    enc = tok(text, return_tensors="pt", truncation=True).to(DEVICE)
    probs = model(**enc).logits.softmax(-1)[0].cpu().tolist()
    labels = [model.config.id2label[i] for i in range(len(probs))]
    ranked = sorted(zip(labels, probs), key=lambda x: -x[1])
    return {"probs": [{"label": l, "p": round(p, 4)} for l, p in ranked], "top": ranked[0][0],
            "metrics": m.get("metrics", {})}


# ------------------------------------------------------------------ Q7
def q7(f, img):
    return q7_denoise(img, f)


# ------------------------------------------------------------------ Q11
@torch.no_grad()
def q11(f, img):
    m = registry.get("blip_vqa")
    question = (f.get("question") or "").strip()
    if not question:
        raise ValueError("Ask a question about the image.")
    inputs = m["proc"](shrink(img, 768), question, return_tensors="pt").to(DEVICE)
    out = m["model"].generate(**inputs, num_beams=3, max_new_tokens=20)
    return {"question": question, "answer": m["proc"].decode(out[0], skip_special_tokens=True)}


# ------------------------------------------------------------------ Q14
CATEGORIES = ["shirt", "trousers", "shoes", "bag", "watch", "glasses", "jacket", "belt", "hat", "laptop",
              "smartphone", "headphones", "bottle", "mug", "chair", "sofa", "book", "backpack"]
COLORS = ["red", "blue", "green", "yellow", "black", "white", "grey", "brown", "pink", "orange", "purple", "beige"]


@torch.no_grad()
def _clip_rank(img, labels, template, topk=3):
    m = registry.get("clip")
    inputs = m["proc"](text=[template.format(l) for l in labels], images=img, return_tensors="pt", padding=True).to(DEVICE)
    probs = m["model"](**inputs).logits_per_image.softmax(-1)[0]
    top = probs.topk(min(topk, len(labels)))
    return [{"label": labels[i], "p": round(p.item(), 4)} for p, i in zip(top.values, top.indices)]


@torch.no_grad()
def _blip_caption(img, prompt=None):
    m = registry.get("blip_caption")
    inputs = (m["proc"](img, prompt, return_tensors="pt") if prompt else m["proc"](img, return_tensors="pt")).to(DEVICE)
    out = m["model"].generate(**inputs, max_new_tokens=40, num_beams=4)
    return m["proc"].decode(out[0], skip_special_tokens=True)


def q14(f, img):
    img = shrink(img, 768)
    cats = _clip_rank(img, CATEGORIES, "a product photo of a {}")
    cat = cats[0]["label"]
    cols = _clip_rank(img, COLORS, "a {} " + cat)
    color = cols[0]["label"]
    plain = _blip_caption(img)
    prompted = _blip_caption(img, f"a product photo of a {color} {cat}")
    description = (f"This is a {color} {cat}. {plain.capitalize()}. Detected with {cats[0]['p']:.0%} confidence "
                   f"for the category and {cols[0]['p']:.0%} for the colour.")
    return {"category": cats, "color": cols, "caption": plain, "prompted": prompted, "description": description}


# ------------------------------------------------------------------ Q15
LABELS = ["negative", "neutral", "positive"]
IMG_PROMPTS = {"negative": "a sad, gloomy, disturbing or unpleasant photo",
               "neutral": "an ordinary, neutral photo",
               "positive": "a happy, joyful, bright and pleasant photo"}


@torch.no_grad()
def q15(f, img):
    text = (f.get("text") or "").strip()
    if not text:
        raise ValueError("Write the caption of the post.")
    r = registry.get("roberta_sentiment")
    enc = r["tok"](text, return_tensors="pt", truncation=True, max_length=128).to(DEVICE)
    p = r["model"](**enc).logits.softmax(-1)[0].cpu().numpy()
    label2id = {k.lower(): v for k, v in r["model"].config.label2id.items()}
    p_text = [float(p[label2id[l]]) for l in LABELS]

    c = registry.get("clip")
    inputs = c["proc"](text=[IMG_PROMPTS[l] for l in LABELS], images=shrink(img, 768),
                       return_tensors="pt", padding=True).to(DEVICE)
    p_img = c["model"](**inputs).logits_per_image.softmax(-1)[0].cpu().tolist()
    return {"labels": LABELS, "text": [round(x, 4) for x in p_text], "image": [round(x, 4) for x in p_img]}


RUNNERS = {1: q1, 2: q2, 3: q3, 4: q4, 5: q5, 6: q6, 7: q7, 11: q11, 14: q14, 15: q15}


def run(q, fields, img):
    t0 = time.time()
    out = RUNNERS[q](fields, img)
    out["seconds"] = round(time.time() - t0, 2)
    return out
