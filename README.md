# ✦ NLP & Computer Vision Lab

Fifteen NLP and computer-vision tasks built with **PyTorch** and **Hugging Face**, with an interactive demo website that runs on your own machine.

**Assignment 01**  
**Student:** Kudraat Aboud  
**Roll no.:** ZDA23B021  
**Course:** Z3008  
**Submitted:** 29 November 2026

---

## Run the demo

**You need:** Python 3.9+, Git, about 10 GB of free disk space (PyTorch + models), and internet on first run.

```bash
git clone https://github.com/KassieJ14/NLP-CV-LAB-A01.git
cd NLP-CV-LAB-A01
python start.py          # Windows: py start.py if "python" isn't found
```

The first run sets up a virtual environment in `.venv` and installs the requirements (a few minutes, mostly PyTorch). After that it starts in seconds. The site opens at **http://127.0.0.1:7860**. Press **Ctrl+C** in the terminal to stop it.

**Models** (about 6.7 GB in total) are not bundled. Either:

- click **Download all** on the home page and keep browsing while they download in the background (progress shows in the sidebar, and a pop-up tells you when each one is ready), or
- just open a question and press **Run**; its model downloads then, behind a loading screen.

They're cached after the first download. A GPU is used automatically if PyTorch can see one; everything also works on CPU.

**Just want to look around?** `python start.py --mock` runs the whole site without downloading any model (placeholder answers).

### Options

| flag | what it does |
|---|---|
| `--port 8000` | use another port (the next free one is picked if it's taken) |
| `--no-browser` | don't open the browser automatically |
| `--mock` | no model downloads, placeholder answers |
| `--no-venv` | use your current Python instead of `.venv` |
| `--skip-install` | skip the requirements check |
| `--reinstall` | force the requirements to be installed again |

### Q6 needs training first

Q6 is the model I fine-tuned myself. Its weights (~270 MB) are too large for GitHub, so the Q6 page trains it on first use:

- **Quick train**: 2,000 sentences, 1 epoch, a few minutes on a laptop CPU.
- **Full train**: all 16,000 sentences, 3 epochs, exactly as in the notebook (GPU recommended).

The result is saved in `models/q6_emotion`. If you already have the folder saved by the Colab notebook (`emotion-distilbert-final`), copy it to `models/q6_emotion` instead.

---

## The questions

| # | task | page | model |
|---|---|---|---|
| 1 | Image captioning | interactive | BLIP |
| 2 | Translation (English → French) | interactive | MarianMT |
| 3 | Text summarisation | interactive | BART-large-CNN |
| 4 | Question answering | interactive | DistilBERT SQuAD |
| 5 | Grammar error detection & correction | interactive | T5 GrammarCorrector |
| 6 | Emotion classification | interactive (train first) | DistilBERT, fine-tuned |
| 7 | Image denoising | interactive | OpenCV bilateral filter |
| 8 | Eye detection & facial landmarks | showcase | Haar cascades + MediaPipe |
| 9 | Human activity recognition | showcase | VideoMAE |
| 10 | Vehicle detection & counting | showcase | YOLOv8 + ByteTrack |
| 11 | Visual question answering | interactive | BLIP-VQA |
| 12 | Table detection & extraction | showcase | Table Transformer + EasyOCR |
| 13 | Signboard text recognition & translation | showcase | EasyOCR + MarianMT |
| 14 | Product recognition & description | interactive | CLIP + BLIP |
| 15 | Multimodal sentiment analysis | interactive | Twitter-RoBERTa + CLIP |

**Interactive** pages start with a built-in example and let you upload your own image or type your own text. **Showcase** pages present the recorded results of my Colab runs, for tasks that are too slow to run live (video) or need extra libraries.

## Repository layout

```
start.py          one-command launcher
requirements.txt
app/              web server, model code and the website
  server.py       API + static files (Starlette)
  registry.py     model downloads (incl. background queue) and lazy loading
  loaders.py      how each model is loaded
  tasks.py        the model code behind each interactive question
  q6_train.py     in-app fine-tuning for Q6
  static/         HTML, CSS, JS, example images and showcase media
notebooks/        the 15 Google Colab notebooks, with outputs
algorithms/       one-page algorithm sheet per question (steps + flowchart)
reports/          one report per question
models/           created on first use (Q6 model); not committed
```

## Troubleshooting

- **The install fails on PyTorch.** Install it by hand following https://pytorch.org/get-started/locally/ and then run `python start.py --reinstall`.
- **I have an NVIDIA GPU on Windows but it uses the CPU.** The default PyTorch wheel on Windows is CPU-only. Install the CUDA build from the link above into `.venv`.
- **Running out of memory.** Set `NLPCV_MEMORY_MB` (default 4500) to a lower number; least recently used models are unloaded to stay under it.
- **"python3-venv" error on Linux.** `sudo apt install python3-venv`, or run with `--no-venv`.
