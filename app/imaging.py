"""Image helpers shared by the real runners, the mock runners and Q7."""
import base64
import io

import numpy as np
from PIL import Image


def shrink(img, max_side=1280):
    """Downscale very large uploads so inference stays quick."""
    w, h = img.size
    scale = max_side / max(w, h)
    if scale < 1:
        img = img.resize((round(w * scale), round(h * scale)), Image.LANCZOS)
    return img


def to_data_url(img, fmt="JPEG", quality=88):
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    buf = io.BytesIO()
    if fmt == "JPEG":
        img.convert("RGB").save(buf, "JPEG", quality=quality)
        mime = "image/jpeg"
    else:
        img.save(buf, "PNG")
        mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------ Q7
def q7_denoise(img, fields):
    """Q7: bilateral filtering, compared with Gaussian and median blur (OpenCV only)."""
    import cv2
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim

    def num(name, default, lo, hi, cast=float):
        try:
            v = cast(fields.get(name, default))
        except (TypeError, ValueError):
            v = default
        return max(lo, min(hi, v))

    add_noise = fields.get("noise_mode", "add") == "add"
    sigma = num("sigma", 25, 0, 80)
    d = num("d", 9, 3, 15, int)
    sc = num("sigma_color", 75, 5, 200)
    ss = num("sigma_space", 75, 5, 200)
    passes = num("passes", 1, 1, 3, int)

    rgb = np.array(shrink(img, 640).convert("RGB"))
    clean = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if add_noise:
        rng = np.random.default_rng(0)
        noisy = np.clip(clean.astype(np.float32) + rng.normal(0, sigma, clean.shape), 0, 255).astype(np.uint8)
    else:
        noisy = clean.copy()

    bilateral = noisy
    for _ in range(passes):
        bilateral = cv2.bilateralFilter(bilateral, d, sc, ss)
    gaussian = cv2.GaussianBlur(noisy, (d if d % 2 else d + 1,) * 2, 0)
    median = cv2.medianBlur(noisy, 5)

    def rgb_of(bgr):
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    rows = []
    for name, im in [("Noisy input", noisy), ("Gaussian blur", gaussian), ("Median blur", median),
                     ("Bilateral" + (f" x{passes}" if passes > 1 else ""), bilateral)]:
        row = {"name": name}
        if add_noise:
            row["psnr"] = round(float(psnr(clean, im, data_range=255)), 2)
            row["ssim"] = round(float(ssim(clean, im, channel_axis=2, data_range=255)), 3)
        rows.append(row)

    return {
        "noise_added": add_noise,
        "params": {"d": d, "sigma_color": sc, "sigma_space": ss, "sigma": sigma, "passes": passes},
        "images": {
            "clean": to_data_url(rgb_of(clean)), "noisy": to_data_url(rgb_of(noisy)),
            "gaussian": to_data_url(rgb_of(gaussian)), "median": to_data_url(rgb_of(median)),
            "bilateral": to_data_url(rgb_of(bilateral)),
        },
        "metrics": rows,
    }
