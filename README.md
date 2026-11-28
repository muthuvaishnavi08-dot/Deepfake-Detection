# C3F-Net++ Deepfake Detection Website

A local Flask website for your trained **C3F-Net++ M6** image deepfake detector. It follows the M6 model definition and image preprocessing in the uploaded training notebook.

## Website features

- Upload JPG, JPEG, PNG, WEBP or BMP images.
- REAL / FAKE decision using the validation-selected threshold saved in the exported model package.
- Confidence, real probability and fake probability.
- Original image, low-/medium-/high-frequency representations and centered FFT spectrum.
- Low / medium / high frequency-band energy percentages.
- M6 adaptive fusion gate weights and cross-view branch stability values.
- Uses CUDA automatically when available; otherwise CPU.

> Frequency-band percentages describe the image's FFT power distribution. They are not model confidence or fake probabilities. The current website uses the M6 binary prediction and does not display M5 open-set classes (UNKNOWN FAKE / UNCERTAIN).

## 1. Export the trained model

In your training notebook, run the final **Export and Save All Trained Models** section (Section 33). It should create an exported model package similar to:

`<CFG.OUT_DIR>\exported_models\standard__M6_f5_80_20_split_v1_model.pt`

Copy the file ending in `_model.pt` into this website's `models` folder.

Expected default path:

`models/standard__M6_f5_80_20_split_v1_model.pt`

If your RUN_TAG is different, either rename the file to that default name or set an environment variable:

PowerShell:
```powershell
$env:C3F_MODEL_PATH="E:\path\to\your\actual_M6_model.pt"
```

**Use the exported `*_model.pt` package, not the `*_training_checkpoint.pt` raw checkpoint.**

## 2. Create a Python environment (Windows PowerShell)

Use the same Python/PyTorch environment that successfully trained the model if possible. Your notebook's architecture uses PyTorch and `timm`.

```powershell
cd path\to\C3F_Net_Website
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the packages. If your training environment already has a CUDA-enabled PyTorch build, keep that build rather than replacing it with a CPU-only wheel.

```powershell
pip install -r requirements.txt
```

If you need to install the matching CUDA PyTorch build, use the official PyTorch installation selector for your CUDA version, then install the remaining requirements.

## 3. Start the website

```powershell
python app.py
```

Open this address in your browser:

`http://127.0.0.1:5000`

Health check:

`http://127.0.0.1:5000/health`

## 4. Project structure

```text
C3F_Net_Website/
├── app.py
├── inference.py
├── requirements.txt
├── README.md
├── models/
│   └── standard__M6_f5_80_20_split_v1_model.pt  <-- copy your exported model here
├── templates/
│   └── index.html
└── static/
```

## Notes and limitations

- This is a local development website, not a publicly hosted website. It binds to `127.0.0.1`.
- The exported M6 model file is not embedded in this ZIP because it was not included with the uploaded notebook. Copy it from your training machine after export.
- This site uses the exact M6 architecture settings stored in the exported package and loads weights with strict state-dictionary matching. If architecture/weight mismatch occurs, confirm that the package came from the same final trained notebook and variant M6.
- The model was trained using a 224×224 RGB input, ImageNet mean/std normalization, and no face cropping by default. The website uses the same evaluation preprocessing.
- Threshold is read from `validation_threshold` in the export package; if it is absent, the app falls back to 0.5 and reports that threshold on the page.
- The project is a research prototype. A prediction should not be treated as definitive proof of manipulation.
