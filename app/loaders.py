"""How each model is loaded. Called by the registry the first time it is needed."""
import json

import torch
from transformers import (AutoModelForQuestionAnswering, AutoModelForSeq2SeqLM,
                          AutoModelForSequenceClassification, AutoTokenizer,
                          BlipForConditionalGeneration, BlipForQuestionAnswering,
                          BlipProcessor, CLIPModel, CLIPProcessor)

from . import config

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _seq2seq(name):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name).to(DEVICE).eval()
    return {"tok": tok, "model": model}


def blip_caption():
    name = "Salesforce/blip-image-captioning-base"
    return {"proc": BlipProcessor.from_pretrained(name),
            "model": BlipForConditionalGeneration.from_pretrained(name).to(DEVICE).eval()}


def marian_en_fr():
    return _seq2seq("Helsinki-NLP/opus-mt-en-fr")


def bart_cnn():
    return _seq2seq("facebook/bart-large-cnn")


def distilbert_squad():
    name = "distilbert-base-cased-distilled-squad"
    return {"tok": AutoTokenizer.from_pretrained(name),
            "model": AutoModelForQuestionAnswering.from_pretrained(name).to(DEVICE).eval()}


def t5_grammar():
    return _seq2seq("deep-learning-analytics/GrammarCorrector")


def emotion():
    path = str(config.Q6_DIR)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(DEVICE).eval()
    metrics = {}
    mfile = config.Q6_DIR / "metrics.json"
    if mfile.exists():
        metrics = json.loads(mfile.read_text())
    return {"tok": tok, "model": model, "metrics": metrics}


def blip_vqa():
    name = "Salesforce/blip-vqa-base"
    return {"proc": BlipProcessor.from_pretrained(name),
            "model": BlipForQuestionAnswering.from_pretrained(name).to(DEVICE).eval()}


def clip():
    name = "openai/clip-vit-base-patch32"
    return {"proc": CLIPProcessor.from_pretrained(name),
            "model": CLIPModel.from_pretrained(name).to(DEVICE).eval()}


def roberta_sentiment():
    name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    return {"tok": AutoTokenizer.from_pretrained(name),
            "model": AutoModelForSequenceClassification.from_pretrained(name).to(DEVICE).eval()}


LOADERS = {
    "blip_caption": blip_caption, "marian_en_fr": marian_en_fr, "bart_cnn": bart_cnn,
    "distilbert_squad": distilbert_squad, "t5_grammar": t5_grammar, "emotion": emotion,
    "blip_vqa": blip_vqa, "clip": clip, "roberta_sentiment": roberta_sentiment,
}
