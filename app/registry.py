"""Lazy model registry.

Models are only downloaded and loaded the first time a question needs them.
`prepare(q)` starts a background job that fetches and loads everything that
question needs and reports progress, so the page can show a loading screen.
"""
import gc
import threading
import time
from collections import OrderedDict
from pathlib import Path

from . import config

# key -> what it is, which Hub repos it needs and roughly how big it is (MB)
MODELS = {
    "blip_caption": {"label": "BLIP captioning", "repos": ["Salesforce/blip-image-captioning-base"], "mb": 990},
    "marian_en_fr": {"label": "MarianMT English to French", "repos": ["Helsinki-NLP/opus-mt-en-fr"], "mb": 300},
    "bart_cnn": {"label": "BART-large-CNN", "repos": ["facebook/bart-large-cnn"], "mb": 1630},
    "distilbert_squad": {"label": "DistilBERT SQuAD", "repos": ["distilbert-base-cased-distilled-squad"], "mb": 260},
    "t5_grammar": {"label": "T5 GrammarCorrector", "repos": ["deep-learning-analytics/GrammarCorrector"], "mb": 900},
    "emotion": {"label": "my fine-tuned DistilBERT", "repos": [], "mb": 270, "local": True},
    "blip_vqa": {"label": "BLIP-VQA", "repos": ["Salesforce/blip-vqa-base"], "mb": 1540},
    "clip": {"label": "CLIP ViT-B/32", "repos": ["openai/clip-vit-base-patch32"], "mb": 605},
    "roberta_sentiment": {"label": "Twitter-RoBERTa sentiment",
                          "repos": ["cardiffnlp/twitter-roberta-base-sentiment-latest"], "mb": 500},
}

# question number -> model keys it needs (Q7 is pure OpenCV, so nothing to load)
NEEDS = {
    1: ["blip_caption"], 2: ["marian_en_fr"], 3: ["bart_cnn"], 4: ["distilbert_squad"],
    5: ["t5_grammar"], 6: ["emotion"], 7: [], 11: ["blip_vqa"],
    14: ["clip", "blip_caption"], 15: ["roberta_sentiment", "clip"],
}
INTERACTIVE = sorted(NEEDS)

_loaded = OrderedDict()          # key -> loaded object, most recently used last
_mock_loaded = set()
_load_lock = threading.Lock()    # one load at a time
_jobs = {}                       # q -> Job
_jobs_lock = threading.Lock()
_mock_trained = {"done": False}  # flipped by the mock trainer


class Job:
    def __init__(self, q):
        self.q = q
        self.state = "running"   # running | done | error
        self.progress = 0.0
        self.stage = "Getting ready"
        self.detail = ""
        self.error = None
        self.started = time.time()

    def as_dict(self):
        return {"q": self.q, "state": self.state, "progress": round(self.progress, 4),
                "stage": self.stage, "detail": self.detail, "error": self.error,
                "elapsed": round(time.time() - self.started, 1)}


# ---------------------------------------------------------------- status
def q6_trained():
    if config.MOCK:
        return _mock_trained["done"]
    return (config.Q6_DIR / "config.json").exists()


def is_loaded(key):
    return key in (_mock_loaded if config.MOCK else _loaded)


def ready(q):
    return all(is_loaded(k) for k in NEEDS.get(q, []))


def device_name():
    if config.MOCK:
        return "mock"
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def status():
    with _jobs_lock:
        jobs = {q: j.as_dict() for q, j in _jobs.items()}
    loaded = list(_mock_loaded) if config.MOCK else list(_loaded)
    qs = {}
    for q, keys in NEEDS.items():
        qs[q] = {
            "ready": ready(q),
            "needs": [{"key": k, "label": MODELS[k]["label"], "mb": MODELS[k]["mb"], "loaded": is_loaded(k)} for k in keys],
            "need_training": q == 6 and not q6_trained(),
        }
    return {"device": device_name(), "mock": config.MOCK,
            "loaded": [{"key": k, "label": MODELS[k]["label"]} for k in loaded],
            "questions": qs, "jobs": jobs}


# ---------------------------------------------------------------- access
def get(key):
    """Return a loaded model bundle (raises if it has not been prepared)."""
    if key not in _loaded:
        raise RuntimeError(f"{MODELS[key]['label']} is not loaded yet")
    _loaded.move_to_end(key)
    return _loaded[key]


def unload(key):
    _mock_loaded.discard(key)
    if key in _loaded:
        del _loaded[key]
        _free_memory()


def _free_memory():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _make_room(new_key, keep):
    used = sum(MODELS[k]["mb"] for k in _loaded)
    for k in list(_loaded):
        if used + MODELS[new_key]["mb"] <= config.MEMORY_BUDGET_MB:
            break
        if k in keep:
            continue
        used -= MODELS[k]["mb"]
        del _loaded[k]
    _free_memory()


# ---------------------------------------------------------------- downloading
_WEIGHT_EXT = (".bin", ".h5", ".msgpack", ".ot", ".onnx", ".tflite", ".pt", ".pth", ".ckpt", ".mlmodel", ".safetensors")
_SKIP_EXT = (".md", ".png", ".jpg", ".jpeg", ".gif", ".webp")


def _wanted_files(repo):
    """List the files from_pretrained actually needs, plus their total size."""
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, files_metadata=True)
    files = [(s.rfilename, s.size or 0) for s in info.siblings]
    has_st = any(f.endswith(".safetensors") for f, _ in files)
    keep = []
    for f, size in files:
        low = f.lower()
        if "/" in f or low.endswith(_SKIP_EXT) or low.startswith("."):
            continue
        if low.endswith(_WEIGHT_EXT):
            if low.endswith(".safetensors") or (low.endswith(".bin") and not has_st):
                keep.append((f, size))
            continue
        keep.append((f, size))
    return [f for f, _ in keep], sum(s for _, s in keep)


def _blob_bytes(repo):
    from huggingface_hub import constants
    blobs = Path(constants.HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "blobs"
    if not blobs.exists():
        return 0
    total = 0
    for p in blobs.iterdir():
        try:
            total += p.stat().st_size
        except OSError:
            pass
    return total


def _download(repo, on_fraction):
    """Download a repo into the normal Hugging Face cache, reporting a 0..1 fraction."""
    from huggingface_hub import snapshot_download
    try:
        allow, total = _wanted_files(repo)
    except Exception:
        allow, total = None, 0   # offline or Hub unreachable: rely on the cache
    if allow is None:
        try:
            snapshot_download(repo, local_files_only=True)
        except Exception:
            pass
        on_fraction(1.0)
        return

    done = threading.Event()
    errors = []

    def worker():
        try:
            snapshot_download(repo, allow_patterns=allow)
        except Exception as e:  # noqa: BLE001
            errors.append(e)
        finally:
            done.set()

    threading.Thread(target=worker, daemon=True).start()
    while not done.wait(0.4):
        if total:
            on_fraction(min(0.99, _blob_bytes(repo) / total))
    if errors:
        raise errors[0]
    on_fraction(1.0)


# ---------------------------------------------------------------- preparing
def prepare(q):
    """Start (or return) the background job that makes question q ready."""
    with _jobs_lock:
        job = _jobs.get(q)
        if job and job.state == "running":
            return job.as_dict()
        job = Job(q)
        _jobs[q] = job
    target = _mock_prepare if config.MOCK else _real_prepare
    threading.Thread(target=target, args=(job,), daemon=True).start()
    return job.as_dict()


def job_status(q):
    with _jobs_lock:
        job = _jobs.get(q)
        return job.as_dict() if job else {"q": q, "state": "idle", "progress": 1.0 if ready(q) else 0.0}


def _real_prepare(job):
    keys = NEEDS.get(job.q, [])
    try:
        if job.q == 6 and not q6_trained():
            raise RuntimeError("The emotion model has not been trained yet. Train it on this page first.")
        missing = [k for k in keys if k not in _loaded]
        n = max(1, len(missing))
        with _load_lock:
            for i, key in enumerate(missing):
                meta = MODELS[key]
                base = i / n
                for repo in meta["repos"]:
                    job.stage = f"Downloading {meta['label']}"
                    job.detail = f"about {meta['mb']} MB, only the first time" if meta["mb"] else ""

                    def frac(f, base=base):
                        job.progress = base + 0.85 * f / n
                    _download(repo, frac)
                job.stage = f"Loading {meta['label']} into memory"
                job.detail = ""
                job.progress = base + 0.88 / n
                _make_room(key, keep=set(keys))
                from . import loaders
                _loaded[key] = loaders.LOADERS[key]()
                job.progress = (i + 1) / n
        job.stage, job.detail, job.progress, job.state = "Ready", "", 1.0, "done"
    except Exception as e:  # noqa: BLE001
        job.state, job.error = "error", f"{type(e).__name__}: {e}"


def _mock_prepare(job):
    keys = NEEDS.get(job.q, [])
    try:
        if job.q == 6 and not q6_trained():
            raise RuntimeError("The emotion model has not been trained yet. Train it on this page first.")
        missing = [k for k in keys if k not in _mock_loaded]
        n = max(1, len(missing))
        for i, key in enumerate(missing):
            meta = MODELS[key]
            job.stage = f"Downloading {meta['label']}"
            job.detail = f"about {meta['mb']} MB, only the first time"
            for s in range(20):
                job.progress = (i + 0.85 * s / 20) / n
                time.sleep(0.1)
            job.stage = f"Loading {meta['label']} into memory"
            job.detail = ""
            time.sleep(0.5)
            _mock_loaded.add(key)
            job.progress = (i + 1) / n
        job.stage, job.progress, job.state = "Ready", 1.0, "done"
    except Exception as e:  # noqa: BLE001
        job.state, job.error = "error", str(e)


def set_mock_trained():
    _mock_trained["done"] = True
