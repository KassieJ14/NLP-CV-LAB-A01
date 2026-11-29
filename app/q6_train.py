"""Q6: fine-tune DistilBERT on dair-ai/emotion from inside the website.

The trained model is too big to keep in the repository, so the first visit to
the Q6 page trains it here (or you can copy the folder saved by the Colab
notebook into models/q6_emotion). Same recipe as notebooks/Q06.
"""
import json
import random
import shutil
import threading
import time

from . import config, registry

MODES = {
    # quick: a 2,000-sentence subset for one epoch, a few minutes on a laptop CPU
    "quick": {"train": 2000, "test": 500, "epochs": 1, "batch": 16, "lr": 5e-5},
    # full: exactly the notebook recipe, 16,000 sentences for three epochs (GPU recommended)
    "full": {"train": None, "test": None, "epochs": 3, "batch": 32, "lr": 2e-5},
}

_lock = threading.Lock()
_job = {"state": "idle"}


def status():
    with _lock:
        return dict(_job)


def _set(**kw):
    with _lock:
        _job.update(kw)


def start(mode):
    if mode not in MODES:
        mode = "quick"
    with _lock:
        if _job.get("state") == "running":
            return dict(_job)
        _job.clear()
        _job.update({"state": "running", "mode": mode, "stage": "Getting ready", "progress": 0.0,
                     "step": 0, "total": 0, "loss": None, "losses": [], "eta": None,
                     "started": time.time(), "error": None, "metrics": None})
    target = _mock_train if config.MOCK else _train
    threading.Thread(target=target, args=(mode,), daemon=True).start()
    return status()


def _mock_train(mode):
    total = 40
    _set(stage="Downloading the emotion dataset", progress=0.03)
    time.sleep(1.2)
    _set(stage="Tokenising sentences", progress=0.07)
    time.sleep(0.8)
    loss = 1.75
    t0 = time.time()
    for step in range(1, total + 1):
        time.sleep(0.18)
        loss = max(0.25, loss * 0.94 + random.uniform(-0.03, 0.03))
        el = time.time() - t0
        with _lock:
            _job["losses"].append(round(loss, 3))
        _set(stage="Training", step=step, total=total, loss=round(loss, 3), progress=0.1 + 0.8 * step / total,
             eta=round(el / step * (total - step), 1))
    _set(stage="Evaluating on the test set", progress=0.93)
    time.sleep(1.0)
    metrics = {"accuracy": 0.912, "macro_f1": 0.871, "mode": mode, "train_size": 2000, "test_size": 500,
               "epochs": 1, "seconds": 10}
    registry.set_mock_trained()
    _set(stage="Done", progress=1.0, state="done", metrics=metrics, eta=0)


def _train(mode):
    try:
        import numpy as np
        from datasets import load_dataset
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
        from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                                  Trainer, TrainerCallback, TrainingArguments)

        cfg = MODES[mode]
        _set(stage="Downloading the emotion dataset", progress=0.02)
        ds = load_dataset("dair-ai/emotion", "split")
        label_names = ds["train"].features["label"].names
        train = ds["train"].shuffle(seed=42)
        if cfg["train"]:
            train = train.select(range(cfg["train"]))
        test = ds["test"] if not cfg["test"] else ds["test"].shuffle(seed=0).select(range(cfg["test"]))

        _set(stage="Downloading DistilBERT and tokenising", progress=0.05)
        checkpoint = "distilbert-base-uncased"
        tok = AutoTokenizer.from_pretrained(checkpoint)
        train = train.map(lambda b: tok(b["text"], truncation=True), batched=True)
        test = test.map(lambda b: tok(b["text"], truncation=True), batched=True)
        id2label = dict(enumerate(label_names))
        model = AutoModelForSequenceClassification.from_pretrained(
            checkpoint, num_labels=len(label_names), id2label=id2label, label2id={v: k for k, v in id2label.items()})

        t0 = time.time()

        class Progress(TrainerCallback):
            def on_step_end(self, args, state, control, **kw):
                total = max(1, state.max_steps)
                el = time.time() - t0
                _set(stage="Training", step=state.global_step, total=total,
                     progress=0.1 + 0.8 * state.global_step / total,
                     eta=round(el / max(1, state.global_step) * (total - state.global_step), 1))

            def on_log(self, args, state, control, logs=None, **kw):
                if logs and "loss" in logs:
                    with _lock:
                        _job["losses"].append(round(float(logs["loss"]), 3))
                    _set(loss=round(float(logs["loss"]), 3))

        work = config.MODELS_DIR / "_q6_work"
        args = TrainingArguments(
            output_dir=str(work), learning_rate=cfg["lr"], per_device_train_batch_size=cfg["batch"],
            per_device_eval_batch_size=64, num_train_epochs=cfg["epochs"], weight_decay=0.01,
            eval_strategy="no", save_strategy="no", logging_steps=10, report_to="none",
            disable_tqdm=True, seed=42)
        trainer = Trainer(model=model, args=args, train_dataset=train,
                          data_collator=DataCollatorWithPadding(tok), callbacks=[Progress()])
        _set(stage="Training", progress=0.1)
        trainer.train()

        _set(stage="Evaluating on the test set", progress=0.92, eta=None)
        out = trainer.predict(test)
        y_pred = np.argmax(out.predictions, axis=-1)
        y_true = out.label_ids
        report = classification_report(y_true, y_pred, target_names=label_names, output_dict=True, zero_division=0)
        metrics = {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
            "per_class": {n: {k: round(v, 3) for k, v in report[n].items()} for n in label_names},
            "confusion": confusion_matrix(y_true, y_pred).tolist(), "labels": label_names,
            "mode": mode, "train_size": len(train), "test_size": len(test), "epochs": cfg["epochs"],
            "seconds": round(time.time() - t0),
        }

        _set(stage="Saving the model", progress=0.97)
        registry.unload("emotion")
        if config.Q6_DIR.exists():
            shutil.rmtree(config.Q6_DIR)
        config.Q6_DIR.mkdir(parents=True)
        trainer.save_model(str(config.Q6_DIR))
        tok.save_pretrained(str(config.Q6_DIR))
        (config.Q6_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
        shutil.rmtree(work, ignore_errors=True)
        _set(stage="Done", progress=1.0, state="done", metrics=metrics, eta=0)
    except Exception as e:  # noqa: BLE001
        _set(state="error", error=f"{type(e).__name__}: {e}")
