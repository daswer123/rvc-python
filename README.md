<div align="center">

# RVC Python

**English** | [Русский](README.ru.md)

[![PyPI version](https://img.shields.io/pypi/v/rvc-python?color=blue)](https://pypi.org/project/rvc-python/)
[![Python](https://img.shields.io/badge/python-3.9%20--%203.12-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B%20%7C%20CUDA%20%7C%20Blackwell-ee4c2c)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Retrieval-based Voice Conversion without the heavy WebUI.**  
Run RVC from your terminal, embed it in 5 lines of Python, or spin up a FastAPI voice server in seconds.

</div>

| | | |
|---|---|---|
| **[Quick Start](#quick-start)**<br>CLI, Python, and HTTP API in 30 seconds | **[Installation](#installation)**<br>CPU, NVIDIA CUDA, Blackwell RTX 50xx & Docker | **[HTTP API](#http-api)**<br>REST endpoints, Swagger `/docs`, live model switching |
| **[Model Layout](#model-layout)**<br>Drop `.pth` + `.index` files and go | **[Tuning & Options](#options)**<br>Pitch, RMVPE/Harvest, index rate, consonant protect | **[Platform Notes](#platform-notes)**<br>PyTorch 2.6+, Python 3.11/3.12, macOS MPS |

---

## Why `rvc-python`?

| Typical RVC WebUI setup | `rvc-python` |
|---|---|
| Heavy Gradio UI tied to manual clicks | Headless **CLI**, **Python library**, and **FastAPI server** in one package |
| Reloads weights or breaks when scripted in a loop | Load a model **once** into memory, convert hundreds of files or API requests |
| Breaks on PyTorch 2.6+ (`weights_only` errors) & masks real tracebacks | **PyTorch 2.6+ safe** checkpoint loading with clear error reporting |
| Painful CUDA / RTX 50xx setup | Ready-to-run **Docker** for CPU and NVIDIA CUDA (including **Blackwell**) |

---

## Quick Start

**Terminal (single file or whole folder):**
```bash
rvc-python cli -i input.wav -o output.wav -mp models/voice/voice.pth -de cuda:0
```

**Python (load once, convert many):**
```python
from rvc_python import RVCInference

rvc = RVCInference(device="cuda:0")
rvc.load_model("models/voice/voice.pth")
rvc.set_params(f0method="rmvpe", f0up_key=0, protect=0.33)
rvc.infer_file("input.wav", "output.wav")
```

**HTTP server (for bots, TTS pipelines, and apps):**
```bash
rvc-python api -p 5050 -l -de cuda:0 -md ./rvc_models
# Interactive Swagger UI: http://localhost:5050/docs
```

*(Both `rvc-python` and `python -m rvc_python` work identically.)*

---

## Installation

### 1. Standard install (CPU)

Python **3.10** is recommended for out-of-the-box `fairseq` support:

```bash
python3.10 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install rvc-python
```

### 2. NVIDIA GPU (CUDA / RTX 50xx Blackwell)

Install `rvc-python`, then install the matching PyTorch CUDA build:

```bash
pip install rvc-python

# CUDA 12.8 (NVIDIA Blackwell RTX 50xx, Ada RTX 40xx, Ampere RTX 30xx)
pip install --upgrade torch torchaudio --index-url https://download.pytorch.org/whl/cu128

# Or CUDA 12.4 for older drivers
pip install --upgrade torch torchaudio --index-url https://download.pytorch.org/whl/cu124
```

### 3. Python 3.11 / 3.12

The upstream `fairseq==0.12.2` package on PyPI only supports Python ≤3.10. On Python 3.11+, install `rvc-python` and a patched `fairseq` fork for HuBERT feature extraction:

```bash
pip install rvc-python
pip install git+https://github.com/One-sixth/fairseq.git
```

### 4. Docker (CPU & NVIDIA Blackwell)

No local Python or CUDA juggling required:

```bash
# CPU API server on http://localhost:5050
docker compose up --build

# NVIDIA GPU API server (CUDA 12.8 / Blackwell RTX 50xx ready)
docker compose --profile gpu up --build
```

Place your voice models in `./rvc_models/` — the container mounts it automatically.

---

## Usage

### Command Line Interface

Convert a single audio file:
```bash
rvc-python cli -i input.wav -o output.wav -mp path/to/model.pth -ip path/to/model.index -de cuda:0 -me rmvpe -pi 2
```

Batch-convert an entire directory:
```bash
rvc-python cli -d ./input_audio -o ./output_audio -mp path/to/model.pth -de cuda:0
```

### Python Library

```python
from rvc_python import RVCInference

rvc = RVCInference(models_dir="rvc_models", device="cuda:0")
print("Available models:", rvc.list_models())

# Load by folder name from models_dir, or pass a direct .pth path
rvc.load_model("my_voice")
rvc.set_params(
    f0method="rmvpe",
    f0up_key=0,
    index_rate=0.5,
    filter_radius=3,
    resample_sr=0,
    rms_mix_rate=0.25,
    protect=0.33,
)

# Convert one file or a whole folder without reloading the model
rvc.infer_file("line1.wav", "out1.wav")
rvc.infer_dir("./raw_lines", "./converted_lines")

# Free VRAM when done
rvc.unload_model()
```

### HTTP API

Start the server:
```bash
rvc-python api -p 5050 -l -de cuda:0 -md ./rvc_models -pm my_voice
```

| Method | Endpoint | What it does |
|---|---|---|
| `GET` | `/health` | Server status, active device, precision (`is_half`), loaded model |
| `GET` | `/models` | List available models in `models_dir` |
| `POST` | `/models/{model_name}` | Load a model into memory |
| `POST` | `/convert` | Convert base64-encoded audio (`{"audio_data": "..."}`) → WAV bytes |
| `POST` | `/convert_file` | Convert uploaded multipart audio file (`file`) → WAV bytes |
| `GET` | `/params` | Inspect current inference parameters |
| `POST` | `/params` | Update parameters (`{"params": {"f0up_key": 2, "f0method": "rmvpe"}}`) |
| `POST` | `/upload_model` | Upload a `.zip` archive with a model folder into `models_dir` |
| `POST` | `/set_device` | Switch compute device (`{"device": "cuda:0"}` or `{"device": "cpu"}`) |
| `POST` | `/set_models_dir` | Point the server at a different models directory |

Example — convert a file over HTTP:
```python
import requests

requests.post("http://localhost:5050/models/my_voice")

with open("input.wav", "rb") as f:
    resp = requests.post("http://localhost:5050/convert_file", files={"file": ("input.wav", f)})

resp.raise_for_status()
with open("output.wav", "wb") as out:
    out.write(resp.content)
```

Or with base64 JSON (`/convert`):
```python
import base64
import requests

with open("input.wav", "rb") as f:
    audio_b64 = base64.b64encode(f.read()).decode()

resp = requests.post("http://localhost:5050/convert", json={"audio_data": audio_b64})
resp.raise_for_status()
open("output.wav", "wb").write(resp.content)
```

---

## Model Layout

By default, `rvc-python` looks for voice models in `./rvc_models/`. Give each voice its own subfolder with a `.pth` file and an optional `.index` file:

```text
rvc_models/
├── narrator/
│   ├── narrator.pth
│   └── added_IVF256_Flat_nprobe_1_narrator_v2.index
└── character_b/
    └── character_b.pth
```

Base models (`hubert_base.pt`, `rmvpe.pt`, `rmvpe.onnx`) are downloaded automatically on first run from Hugging Face (`Daswer123/RVC_Base`).

---

## Options

### CLI & API flags

| Flag | Default | Description |
|---|---|---|
| `-i`, `--input` | — | Input audio file (`cli` mode) |
| `-d`, `--dir` | — | Input directory for batch conversion (`cli` mode) |
| `-o`, `--output` | `out.wav` | Output file or directory (`cli` mode) |
| `-mp`, `--model` | required in `cli` | Path to `.pth` model file |
| `-ip`, `--index` | `""` | Path to `.index` file (optional) |
| `-md`, `--models_dir` | `rvc_models` | Models folder (`api` mode) |
| `-pm`, `--preload-model` | — | Model name to preload on API startup |
| `-p`, `--port` | `5050` | API server port |
| `-l`, `--listen` | `false` | Bind to `0.0.0.0` instead of `127.0.0.1` |
| `-de`, `--device` | `cpu:0` | Compute device: `cpu`, `cuda:0`, `mps` |
| `-v`, `--version` | `v2` | Model architecture version (`v1` or `v2`) |

### Voice conversion parameters

| Flag / Param | Default (CLI / Python) | What it controls |
|---|---|---|
| `-me` / `f0method` | `rmvpe` / `harvest` | Pitch extractor: `rmvpe` (best balance), `harvest`, `crepe`, `pm` |
| `-pi` / `f0up_key` | `0` | Pitch shift in semitones (`+12` = octave up, `-12` = octave down) |
| `-ir` / `index_rate` | `0.6` / `0.5` | How strongly to blend the `.index` timbre (`0.0` – `1.0`) |
| `-fr` / `filter_radius` | `3` | Median filter radius for pitch smoothing (`harvest`) |
| `-rsr` / `resample_sr` | `0` | Output sample rate (`0` = keep model native rate, or `>=16000`) |
| `-rmr` / `rms_mix_rate` | `0.25` / `1` | Volume envelope mix (`0` = source loudness, `1` = converted loudness) |
| `-pr` / `protect` | `0.5` / `0.33` | Protects voiceless consonants and breath sounds (`0.0` – `0.5`) |

---

## Platform Notes

- **PyTorch 2.6+:** Checkpoints (`.pth`, `rmvpe.pt`, `hubert_base.pt`) load cleanly despite PyTorch 2.6's `weights_only=True` default, and `torch.jit.script` falls back cleanly on newer PyTorch releases.
- **CPU mode on GPU machines:** Passing `-de cpu` or `-de cpu:0` always runs in `fp32` (no `Half` / `batch_norm` crashes on CPU).
- **macOS (Apple Silicon / MPS):** `PYTORCH_ENABLE_MPS_FALLBACK=1` is enabled automatically when MPS is selected so unsupported `Conv1d` ops fall back to CPU instead of crashing.
- **Changelog:** See [GitHub Releases](https://github.com/daswer123/rvc-python/releases).

---

<div align="center">
MIT License · Built by <a href="https://github.com/daswer123">daswer123</a>
</div>
