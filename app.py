
import base64
import io
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Must be set before importing pyplot
import matplotlib.pyplot as plt

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from inference import CFG, build_m6_model, image_to_tensor


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = Path(
    os.environ.get(
        "C3F_MODEL_PATH",
        str(MODEL_DIR / "standard__M6_f5_80_20_split_v1_model.pt")
    )
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp"}
MAX_UPLOAD_MB = 12

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.config["SECRET_KEY"] = os.environ.get(
    "FLASK_SECRET_KEY",
    "change-this-local-development-key"
)

_detector = None
_load_error = None


# ============================================================
# MODEL LOADING
# ============================================================

def load_model():
    global _detector, _load_error

    if _detector is not None:
        return _detector

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained M6 model not found: {MODEL_PATH}. "
            "Copy your exported M6 .pt package into the models folder."
        )

    package = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False
    )

    if (
        not isinstance(package, dict)
        or "model_state_dict" not in package
        or "architecture" not in package
    ):
        raise ValueError(
            "This is not a C3F-Net exported model package. "
            "Use the *_model.pt file, not the raw training checkpoint."
        )

    if package.get("variant") != "M6":
        raise ValueError(
            f"Expected M6 checkpoint, found {package.get('variant')!r}."
        )

    model = build_m6_model(
        package["architecture"],
        int(package["n_gen_classes"]),
        int(package.get("n_identities_in_head", 0))
    )

    model.load_state_dict(
        package["model_state_dict"],
        strict=True
    )

    model.to(DEVICE)
    model.eval()

    threshold = package.get("validation_threshold")

    if threshold is None:
        threshold = 0.5

    _detector = {
        "model": model,
        "threshold": float(threshold),
        "package": package
    }

    _load_error = None

    print(f"M6 model loaded successfully | device={DEVICE}")
    print(f"Validation threshold: {_detector['threshold']:.4f}")

    return _detector


# ============================================================
# IMAGE VISUALIZATION
# ============================================================

def b64_png(array, cmap=None):

    fig = plt.figure(figsize=(4, 4), dpi=110)

    try:
        ax = fig.add_axes([0, 0, 1, 1])

        if array.ndim == 2:
            ax.imshow(
                array,
                cmap=cmap or "gray"
            )
        else:
            ax.imshow(
                np.clip(array, 0, 1)
            )

        ax.axis("off")

        buf = io.BytesIO()

        fig.savefig(
            buf,
            format="png",
            bbox_inches="tight",
            pad_inches=0
        )

        buf.seek(0)

        return base64.b64encode(
            buf.getvalue()
        ).decode("ascii")

    finally:
        plt.close(fig)


# ============================================================
# FREQUENCY DOMAIN ANALYSIS
# ============================================================

def frequency_analysis(image):

    size = CFG.IMG_SIZE

    rgb = np.asarray(
        ImageOps.exif_transpose(image)
        .convert("RGB")
        .resize(
            (size, size),
            Image.Resampling.BILINEAR
        ),
        dtype=np.float32
    ) / 255.0

    gray = (
        0.299 * rgb[..., 0]
        + 0.587 * rgb[..., 1]
        + 0.114 * rgb[..., 2]
    ).astype(np.float32)

    # Fourier transform
    spectrum_complex = np.fft.fftshift(
        np.fft.fft2(gray)
    )

    magnitude = np.abs(spectrum_complex)
    power = magnitude ** 2

    h, w = gray.shape

    yy, xx = np.ogrid[:h, :w]

    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0

    radius = np.sqrt(
        ((yy - cy) / max(cy, 1)) ** 2
        + ((xx - cx) / max(cx, 1)) ** 2
    ) / 2.0

    # Frequency bands
    masks = {
        "Low": radius < 0.12,

        "Medium": (
            (radius >= 0.12)
            & (radius < 0.35)
        ),

        "High": radius >= 0.35
    }

    total = float(power.sum()) + 1e-12

    energy = {
        name: (
            100.0 * float(power[mask].sum()) / total
        )
        for name, mask in masks.items()
    }

    bands = {}

    for name, mask in masks.items():

        filtered = np.fft.ifft2(
            np.fft.ifftshift(
                spectrum_complex * mask
            )
        ).real

        lo, hi = np.percentile(
            filtered,
            [1, 99]
        )

        bands[name] = np.clip(
            (filtered - lo) / (hi - lo + 1e-8),
            0,
            1
        )

    fft_log = np.log1p(magnitude)

    return rgb, bands, fft_log, energy


# ============================================================
# M6 PREDICTION
# ============================================================

def predict(image):

    bundle = load_model()

    x = image_to_tensor(image).to(DEVICE)

    with torch.inference_mode():

        output = bundle["model"](
            x,
            grl_lambda=0.0
        )

        logit = output["logit"].float()

        probability = float(
            torch.sigmoid(logit).item()
        )

        gates = (
            output["gates"]
            .float()
            .squeeze(0)
            .detach()
            .cpu()
            .numpy()
            .tolist()
        )

        stability = output.get("branch_stability")

        stability_values = (
            stability.float()
            .squeeze(0)
            .detach()
            .cpu()
            .numpy()
            .tolist()
            if stability is not None
            else []
        )

    threshold = bundle["threshold"]

    label = (
        "FAKE"
        if probability >= threshold
        else "REAL"
    )

    confidence = max(
        probability,
        1.0 - probability
    )

    # Frequency analysis
    rgb, bands, fft_log, energy = frequency_analysis(image)

    # Convert visualizations to Base64
    original_b64 = b64_png(rgb)

    result = {
        "label": label,

        "fake_probability": probability * 100,

        "real_probability": (1 - probability) * 100,

        "confidence": confidence * 100,

        "threshold": threshold,

        "energy": energy,

        "gates": gates,

        "stability": stability_values,

        "images": {
            "original": original_b64,

            "low": b64_png(bands["Low"]),

            "medium": b64_png(bands["Medium"]),

            "high": b64_png(bands["High"]),

            "fft": b64_png(
                fft_log,
                cmap="magma"
            )
        },

        "model_name": bundle["package"].get(
            "model_name",
            "C3F-Net++ M6"
        ),

        "device": str(DEVICE)
    }

    return result


# ============================================================
# MAIN WEBSITE ROUTE
# ============================================================

@app.route("/", methods=["GET", "POST"])
def index():

    result = None
    error = None
    filename = None

    if request.method == "POST":

        uploaded = request.files.get("image")

        if not uploaded or not uploaded.filename:

            error = "Choose an image before clicking Analyse."

        else:

            filename = secure_filename(
                uploaded.filename
            )

            ext = (
                filename.rsplit(".", 1)[-1].lower()
                if "." in filename
                else ""
            )

            if ext not in ALLOWED_EXTENSIONS:

                error = (
                    "Unsupported image format. "
                    "Upload JPG, JPEG, PNG, WEBP or BMP."
                )

            else:

                try:

                    raw = uploaded.read()

                    # Validate uploaded image
                    image = Image.open(
                        io.BytesIO(raw)
                    )

                    image.verify()

                    # Reopen after verification
                    image = Image.open(
                        io.BytesIO(raw)
                    )

                    image = ImageOps.exif_transpose(image).convert("RGB")

                    result = predict(image)

                except FileNotFoundError as exc:

                    error = str(exc)

                except (
                    UnidentifiedImageError,
                    OSError,
                    ValueError
                ) as exc:

                    error = (
                        f"Could not process this image: {exc}"
                    )

                except Exception as exc:

                    app.logger.exception(
                        "Prediction failed"
                    )

                    error = (
                        f"Prediction failed: {exc}"
                    )

    return render_template(
        "index.html",
        result=result,
        error=error,
        filename=filename,
        device=str(DEVICE)
    )


# ============================================================
# UPLOAD SIZE ERROR HANDLER
# ============================================================

@app.errorhandler(413)
def too_large(_):

    return render_template(
        "index.html",
        error=(
            f"Image exceeds the {MAX_UPLOAD_MB} MB upload limit."
        ),
        device=str(DEVICE)
    ), 413


# ============================================================
# HEALTH CHECK API
# ============================================================

@app.route("/health")
def health():

    try:

        bundle = load_model()

        return {
            "status": "ready",

            "model": bundle["package"].get(
                "model_name",
                "C3F-Net++ M6"
            ),

            "device": str(DEVICE),

            "threshold": bundle["threshold"]
        }

    except Exception as exc:

        return {
            "status": "model_not_ready",

            "detail": str(exc),

            "device": str(DEVICE)
        }, 503


# ============================================================
# APPLICATION START
# ============================================================

if __name__ == "__main__":

    print(
        f"C3F-Net++ website starting | device={DEVICE}"
    )

    print(
        f"Expected model package: {MODEL_PATH}"
    )

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )
