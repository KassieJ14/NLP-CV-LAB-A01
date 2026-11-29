"""The local web server. Started by start.py; serves the site and the model API."""
import io
import json
import re
import threading

from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import config, q6_train, registry
from .imaging import shrink

IMAGE_QS = {1, 7, 11, 14, 15}
_run_lock = threading.Lock()     # one inference at a time keeps memory predictable

if config.MOCK:
    from . import mock as runner
else:
    from . import tasks as runner


def _err(msg, code=400, **extra):
    return JSONResponse({"error": msg, **extra}, status_code=code)


def _q(request):
    try:
        q = int(request.path_params["q"])
    except (KeyError, ValueError):
        return None
    return q if q in registry.NEEDS else None


async def api_status(request):
    s = registry.status()
    s["training"] = q6_train.status()
    return JSONResponse(s)


async def api_prepare(request):
    q = _q(request)
    if q is None:
        return _err("Unknown or non-interactive question", 404)
    if request.method == "POST":
        return JSONResponse(registry.prepare(q))
    return JSONResponse(registry.job_status(q))


async def api_downloads(request):
    if request.method == "POST":
        try:
            body = await request.json()
        except json.JSONDecodeError:
            body = {}
        if body.get("cancel"):
            return JSONResponse({"downloads": registry.cancel_download(str(body["cancel"]))})
        keys = [k for k in body.get("keys", []) if isinstance(k, str)]
        return JSONResponse({"downloads": registry.queue_downloads(keys)})
    return JSONResponse({"downloads": registry.downloads()})


def _locked_run(q, fields, img):
    with _run_lock:
        return runner.run(q, fields, img)


async def api_run(request):
    q = _q(request)
    if q is None:
        return _err("Unknown or non-interactive question", 404)
    if q == 6 and not registry.q6_trained():
        return _err("The emotion model needs training first.", 409, need_training=True)
    if not registry.ready(q):
        return _err("The model is not loaded yet.", 409, need_prepare=True)

    form = await request.form()
    fields = {k: v for k, v in form.items() if isinstance(v, str)}
    img = None
    upload = form.get("image")
    if upload is not None and not isinstance(upload, str):
        data = await upload.read()
        if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
            return _err(f"That file is over {config.MAX_UPLOAD_MB} MB.", 413)
        try:
            img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        except (UnidentifiedImageError, OSError):
            return _err("That file is not an image I can open. Try a JPG or PNG.")
        fields.pop("example", None)
    elif fields.get("example"):
        name = re.sub(r"[^a-z0-9_]", "", fields["example"].lower())
        path = config.EXAMPLES_DIR / f"{name}.jpg"
        if not path.exists():
            return _err("Unknown example image.")
        img = Image.open(path).convert("RGB")
        fields["example"] = name
    if q in IMAGE_QS and img is None:
        return _err("Choose an example image or upload one first.")
    if img is not None:
        img = shrink(img, 1600)
    try:
        result = await run_in_threadpool(_locked_run, q, fields, img)
    except ValueError as e:
        return _err(str(e))
    except Exception as e:  # noqa: BLE001
        return _err(f"{type(e).__name__}: {e}", 500)
    return JSONResponse(result)


async def api_train(request):
    if request.method == "POST":
        try:
            body = await request.json()
        except json.JSONDecodeError:
            body = {}
        return JSONResponse(q6_train.start(body.get("mode", "quick")))
    return JSONResponse(q6_train.status())


def _file_route(folder, suffixes):
    base = (config.ROOT / folder).resolve()

    async def handler(request):
        name = request.path_params["name"]
        path = (base / name).resolve()
        if path.parent != base or path.suffix.lower() not in suffixes or not path.exists():
            return _err("Not found", 404)
        inline = path.suffix.lower() == ".pdf"
        return FileResponse(path, filename=path.name,
                            content_disposition_type="inline" if inline else "attachment")
    return handler


async def index(request):
    return FileResponse(config.STATIC_DIR / "index.html")


routes = [
    Route("/", index),
    Route("/api/status", api_status),
    Route("/api/prepare/{q}", api_prepare, methods=["GET", "POST"]),
    Route("/api/run/{q}", api_run, methods=["POST"]),
    Route("/api/downloads", api_downloads, methods=["GET", "POST"]),
    Route("/api/q6/train", api_train, methods=["GET", "POST"]),
    Route("/files/notebooks/{name}", _file_route("notebooks", {".ipynb"})),
    Route("/files/algorithms/{name}", _file_route("algorithms", {".pdf"})),
    Route("/files/reports/{name}", _file_route("reports", {".pdf"})),
    Mount("/static", StaticFiles(directory=str(config.STATIC_DIR)), name="static"),
]

app = Starlette(routes=routes)
