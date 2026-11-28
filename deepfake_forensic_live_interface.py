"""
Live interface for:
An Intervention-Aware Cross-View Forensic Learning Framework
for Generalizable Image Deepfake Detection with Uncertainty-Guided Open-Set Recognition.

Run:
    pip install gradio torch torchvision pillow numpy matplotlib
    python app.py

Place intervention_aware_cross_view_deepfake.pt beside this file, or set MODEL_PATH.
"""
import io
import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter, ImageEnhance
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode
from pathlib import Path

MODEL_PATH = str(
    Path(__file__).resolve().parent.parent /
    "intervention_cross_view_best.pt"
)

print("Loading model from:", MODEL_PATH)

IMAGE_SIZE = 224
MC_PASSES_DEFAULT = 15
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CrossViewForensicNet(nn.Module):
    """Must remain architecturally consistent with the training notebook."""
    def __init__(self, pretrained=False, dropout=0.35, num_classes=2):
        super().__init__()
        backbone = models.resnet18(weights=None)
        self.encoder = nn.Sequential(*list(backbone.children())[:-1])
        feature_dim = 512
        self.view_embedding = nn.Parameter(torch.randn(1, 3, feature_dim) * 0.02)
        self.cross_view_attention = nn.MultiheadAttention(
            embed_dim=feature_dim, num_heads=8,
            dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(feature_dim)
        self.ffn = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim * 2, feature_dim)
        )
        self.norm2 = nn.LayerNorm(feature_dim)
        self.pool_score = nn.Linear(feature_dim, 1)
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        batch, views, channels, height, width = x.shape
        flat = x.reshape(batch * views, channels, height, width)
        features = self.encoder(flat).flatten(1).reshape(batch, views, -1)
        tokens = features + self.view_embedding
        attended, _ = self.cross_view_attention(tokens, tokens, tokens)
        tokens = self.norm1(tokens + attended)
        tokens = self.norm2(tokens + self.ffn(tokens))
        weights = torch.softmax(self.pool_score(tokens), dim=1)
        fused = torch.sum(weights * tokens, dim=1)
        return self.classifier(fused)

def load_model():
    if not os.path.isfile(MODEL_PATH):
        return None, None, (
            f"Model checkpoint not found: {MODEL_PATH}. "
            "Put intervention_aware_cross_view_deepfake.pt beside app.py "
            "or set the MODEL_PATH environment variable."
        )
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        model = CrossViewForensicNet(pretrained=False).to(DEVICE)
        state = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state)
        model.eval()
        threshold = float(checkpoint.get("energy_threshold", 0.0))
        image_size = int(checkpoint.get("image_size", IMAGE_SIZE))
        return model, threshold, f"Loaded model on {DEVICE}; energy threshold={threshold:.4f}; image size={image_size}"
    except Exception as exc:
        return None, None, f"Could not load checkpoint: {type(exc).__name__}: {exc}"

MODEL, ENERGY_THRESHOLD, MODEL_STATUS = load_model()

resize_transform = transforms.Resize(
    (IMAGE_SIZE, IMAGE_SIZE), interpolation=InterpolationMode.BICUBIC
)
to_tensor = transforms.ToTensor()
normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

def create_views(pil_image):
    img = resize_transform(pil_image.convert("RGB"))
    rgb = to_tensor(img)
    gray = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
    fft = torch.fft.fftshift(torch.fft.fft2(gray))
    magnitude = torch.log1p(torch.abs(fft))
    magnitude = magnitude / (magnitude.max() + 1e-6)
    freq = magnitude.unsqueeze(0).repeat(3, 1, 1)
    blurred = F.avg_pool2d(
        rgb.unsqueeze(0), kernel_size=5, stride=1, padding=2
    ).squeeze(0)
    residual = torch.abs(rgb - blurred)
    residual = residual / (residual.max() + 1e-6)
    rgb = normalize(rgb)
    freq = (freq - 0.5) / 0.5
    residual = (residual - 0.5) / 0.5
    return torch.stack([rgb, freq, residual], dim=0)

def apply_interventions(image, jpeg_quality, blur_radius, noise_level, resize_scale):
    img = image.convert("RGB")
    w, h = img.size
    if resize_scale < 0.999:
        small_w = max(32, int(w * resize_scale))
        small_h = max(32, int(h * resize_scale))
        img = img.resize((small_w, small_h), Image.Resampling.BILINEAR)
        img = img.resize((w, h), Image.Resampling.BICUBIC)
    if blur_radius > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=float(blur_radius)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(jpeg_quality))
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    if noise_level > 0:
        arr = np.asarray(img).astype(np.float32)
        rng = np.random.default_rng(1234)
        arr = np.clip(
            arr + rng.normal(0, float(noise_level), arr.shape), 0, 255
        ).astype(np.uint8)
        img = Image.fromarray(arr)
    return img

def fft_display(image):
    arr = np.asarray(image.convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC
    )).astype(np.float32) / 255.0
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.log1p(np.abs(spectrum))
    mag = (mag - mag.min()) / (mag.max() - mag.min() + 1e-8)
    return mag

def residual_display(image):
    img = image.convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC
    )
    arr = np.asarray(img).astype(np.float32) / 255.0
    # A simple 5x5 local average, matching the notebook's residual concept.
    import PIL.Image as PILImage
    blur = img.filter(ImageFilter.GaussianBlur(radius=1.2))
    blur_arr = np.asarray(blur).astype(np.float32) / 255.0
    residual = np.abs(arr - blur_arr).mean(axis=2)
    residual = residual / (residual.max() + 1e-8)
    return residual

def make_frequency_figure(original, changed):
    f1 = fft_display(original)
    f2 = fft_display(changed)
    delta = np.abs(f2 - f1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].imshow(f1, cmap="magma")
    axes[0].set_title("Original FFT magnitude")
    axes[1].imshow(f2, cmap="magma")
    axes[1].set_title("Intervened FFT magnitude")
    axes[2].imshow(delta, cmap="inferno")
    axes[2].set_title("Absolute frequency-map change")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    return fig

def make_forensic_figure(image, changed):
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    axes[0, 0].imshow(image.convert("RGB"))
    axes[0, 0].set_title("Uploaded image")
    axes[0, 1].imshow(changed.convert("RGB"))
    axes[0, 1].set_title("Intervened image")
    axes[1, 0].imshow(residual_display(image), cmap="gray")
    axes[1, 0].set_title("Original high-pass residual")
    axes[1, 1].imshow(residual_display(changed), cmap="gray")
    axes[1, 1].set_title("Intervened high-pass residual")
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    return fig

def predict_image(image, passes=MC_PASSES_DEFAULT):
    if image is None:
        raise gr.Error("Upload an image first.")
    if MODEL is None:
        raise gr.Error(MODEL_STATUS)
    views = create_views(image).unsqueeze(0).to(DEVICE)
    probabilities, logits_list = [], []
    MODEL.eval()
    # Activate dropout layers only for MC sampling.
    for module in MODEL.modules():
        if isinstance(module, nn.Dropout):
            module.train()
    with torch.no_grad():
        for _ in range(int(passes)):
            logits = MODEL(views)
            logits_list.append(logits)
            probabilities.append(torch.softmax(logits, dim=1))
    mean_probs = torch.stack(probabilities).mean(dim=0)[0]
    mean_logits = torch.stack(logits_list).mean(dim=0)
    entropy = -(mean_probs * torch.log(mean_probs + 1e-8)).sum().item()
    energy = (-torch.logsumexp(mean_logits, dim=1)).item()
    MODEL.eval()

    real_p = float(mean_probs[0].item())
    fake_p = float(mean_probs[1].item())
    pred = "UNKNOWN" if energy > ENERGY_THRESHOLD else (
        "FAKE" if fake_p >= real_p else "REAL"
    )
    confidence = max(real_p, fake_p)
    return pred, real_p, fake_p, entropy, energy, confidence

def analyze(image, jpeg_quality, blur_radius, noise_level, resize_scale, mc_passes):
    if image is None:
        raise gr.Error("Please upload an image.")
    changed = apply_interventions(
        image, jpeg_quality, blur_radius, noise_level, resize_scale
    )
    pred, real_p, fake_p, entropy, energy, confidence = predict_image(
        image, mc_passes
    )
    status = (
        f"## Prediction: **{pred}**\n\n"
        f"- **REAL probability:** {real_p:.2%}\n"
        f"- **FAKE probability:** {fake_p:.2%}\n"
        f"- **Predictive entropy:** {entropy:.4f} nats\n"
        f"- **Energy score:** {energy:.4f}\n"
        f"- **Validation energy threshold:** {ENERGY_THRESHOLD:.4f}\n"
        f"- **Maximum class probability:** {confidence:.2%}\n\n"
        "The prediction is made on the uploaded original image. "
        "The intervention is shown for forensic comparison only."
    )
    return (
        status, changed, make_frequency_figure(image, changed),
        make_forensic_figure(image, changed)
    )

def live_frequency(image, jpeg_quality, blur_radius, noise_level, resize_scale):
    if image is None:
        return None, None
    changed = apply_interventions(
        image, jpeg_quality, blur_radius, noise_level, resize_scale
    )
    return make_frequency_figure(image, changed), make_forensic_figure(image, changed)

with gr.Blocks(title="Cross-View Deepfake Forensic Analyzer", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# Cross-View Deepfake Forensic Analyzer\n"
        "Upload an image to obtain a **REAL / FAKE / UNKNOWN** prediction, "
        "uncertainty estimates, and live forensic frequency visualizations."
    )
    gr.Markdown(f"**Model status:** {MODEL_STATUS}")
    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="Upload image")
            gr.Markdown("### Intervention controls")
            jpeg = gr.Slider(30, 100, value=85, step=1, label="JPEG quality")
            blur = gr.Slider(0, 3, value=0, step=0.1, label="Gaussian blur radius")
            noise = gr.Slider(0, 30, value=0, step=1, label="Noise standard deviation")
            scale = gr.Slider(0.25, 1.0, value=1.0, step=0.05, label="Resize scale")
            passes = gr.Slider(5, 40, value=15, step=5, label="Monte Carlo passes")
            analyze_btn = gr.Button("Analyze image", variant="primary")
        with gr.Column(scale=1):
            prediction = gr.Markdown("## Prediction: waiting for image")
            changed_output = gr.Image(label="Intervened image preview")
    gr.Markdown("## Live frequency-domain analysis")
    frequency_plot = gr.Plot(label="FFT magnitude and frequency-map change")
    forensic_plot = gr.Plot(label="Spatial and residual forensic views")

    analyze_btn.click(
        analyze,
        inputs=[image_input, jpeg, blur, noise, scale, passes],
        outputs=[prediction, changed_output, frequency_plot, forensic_plot]
    )
    # Slider/image changes refresh the visualization without running the classifier.
    for control in [image_input, jpeg, blur, noise, scale]:
        control.change(
            live_frequency,
            inputs=[image_input, jpeg, blur, noise, scale],
            outputs=[frequency_plot, forensic_plot]
        )

    gr.Markdown(
        "**Research note:** Frequency maps are diagnostic visualizations, not "
        "proof of manipulation. The UNKNOWN decision depends on the energy "
        "threshold calibrated on the validation set. Genuine open-set claims "
        "require evaluation on generator/domain data excluded from training "
        "and validation."
    )

if __name__ == "__main__":
    demo.launch()
