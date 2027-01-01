import base64
import io
import os
import subprocess
import sys
import zipfile
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from scipy.io import wavfile

import rvc_python
from rvc_python import RVCInference, __version__
from rvc_python.__main__ import build_parser
from rvc_python.api import create_app
from rvc_python.configs.config import Config
from rvc_python.lib.audio import load_audio
from rvc_python.lib.torch_utils import allow_unsafe_torch_load, torch_load_compat
from rvc_python.modules.vc.pipeline import Pipeline


class _DummyCheckpointObject:
    def __init__(self, value: int):
        self.value = value


def _make_wav_bytes(duration_sec: float = 0.25, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    samples = (np.sin(2 * np.pi * 220.0 * t) * 16000).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, sr, samples)
    return buf.getvalue()


def test_package_exports_and_version():
    assert __version__ == "0.2.0"
    assert rvc_python.RVCInference is RVCInference


def test_config_explicit_cpu_forces_fp32_even_if_cuda_available():
    lib_dir = os.path.dirname(os.path.abspath(rvc_python.__file__))
    with patch("torch.cuda.is_available", return_value=True):
        cfg_colon = Config(lib_dir, "cpu:0")
        cfg_plain = Config(lib_dir, "cpu")
    assert cfg_colon.device == "cpu"
    assert cfg_colon.is_half is False
    assert cfg_plain.device == "cpu"
    assert cfg_plain.is_half is False


def test_torch_load_compat_loads_custom_objects(tmp_path):
    ckpt_path = tmp_path / "dummy.pt"
    torch.save({"obj": _DummyCheckpointObject(42)}, ckpt_path)

    loaded = torch_load_compat(ckpt_path, map_location="cpu")
    assert loaded["obj"].value == 42

    with allow_unsafe_torch_load():
        loaded2 = torch.load(ckpt_path, map_location="cpu")
    assert loaded2["obj"].value == 42


def test_load_audio_file_and_tuple(tmp_path):
    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(_make_wav_bytes(0.2, sr=16000))

    audio = load_audio(str(wav_path), 16000)
    assert isinstance(audio, np.ndarray)
    assert audio.dtype == np.float32
    assert len(audio) > 0

    sr, data = wavfile.read(io.BytesIO(_make_wav_bytes(0.2, sr=24000)))
    resampled = load_audio((sr, data), 16000)
    assert isinstance(resampled, np.ndarray)
    assert len(resampled) > 0


def test_harvest_f0_does_not_cache_stale_audio_for_same_path():
    lib_dir = os.path.dirname(os.path.abspath(rvc_python.__file__))
    cfg = Config(lib_dir, "cpu")
    pipe = Pipeline(tgt_sr=40000, config=cfg, lib_dir=lib_dir)

    t1 = np.linspace(0, 0.3, int(16000 * 0.3), endpoint=False)
    x1 = (0.3 * np.sin(2 * np.pi * 220.0 * t1)).astype(np.float32)
    t2 = np.linspace(0, 0.6, int(16000 * 0.6), endpoint=False)
    x2 = (0.3 * np.sin(2 * np.pi * 220.0 * t2)).astype(np.float32)

    same_path = "reused_temp.wav"
    f0_1, _ = pipe.get_f0(same_path, x1, len(x1) // 160, 0, "harvest", 3)
    f0_2, _ = pipe.get_f0(same_path, x2, len(x2) // 160, 0, "harvest", 3)
    assert len(f0_2) > len(f0_1)


def test_rvc_inference_error_handling_and_resample(tmp_path):
    models_dir = tmp_path / "models"
    m_dir = models_dir / "voice_a"
    m_dir.mkdir(parents=True)
    (m_dir / "voice_a.pth").write_bytes(b"fake")

    rvc = RVCInference(models_dir=str(models_dir), device="cpu", auto_download=False)
    assert rvc.list_models() == ["voice_a"]

    rvc.vc.get_vc = MagicMock()
    rvc.vc.tgt_sr = 40000
    rvc.load_model("voice_a")
    assert rvc.current_model == "voice_a"

    # Simulate vc_single returning error tuple (Issue #43)
    rvc.vc.vc_single = MagicMock(return_value=("WeightsOnlyError: boom", (None, None)))
    with pytest.raises(RuntimeError, match="WeightsOnlyError: boom"):
        rvc.infer_file("in.wav", str(tmp_path / "out.wav"))

    # Simulate vc_single returning (msg, None)
    rvc.vc.vc_single = MagicMock(return_value=("You need to upload an audio", None))
    with pytest.raises(RuntimeError, match="You need to upload an audio"):
        rvc.infer_file(None, str(tmp_path / "out.wav"))

    # Simulate success + resample_sr header
    rvc.set_params(resample_sr=24000, f0up_key=2)
    rvc.vc.vc_single = MagicMock(return_value=np.zeros(2400, dtype=np.int16))
    out_path = tmp_path / "ok.wav"
    rvc.infer_file("in.wav", str(out_path))
    sr, data = wavfile.read(out_path)
    assert sr == 24000
    assert len(data) == 2400

    rvc.unload_model()
    assert rvc.current_model is None


def test_cli_parser_and_module_help():
    parser = build_parser()
    args = parser.parse_args(["cli", "-i", "in.wav", "-o", "out.wav", "-mp", "m.pth", "-de", "cpu"])
    assert args.command == "cli"
    assert args.input == "in.wav"
    assert args.model == "m.pth"

    api_args = parser.parse_args(["api", "-p", "8080", "-l"])
    assert api_args.command == "api"
    assert api_args.port == 8080
    assert api_args.listen is True

    proc = subprocess.run(
        [sys.executable, "-m", "rvc_python", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "cli" in proc.stdout and "api" in proc.stdout


def test_fastapi_routes_and_zip_slip_protection(tmp_path):
    models_dir = tmp_path / "rvc_models"
    models_dir.mkdir()

    rvc = RVCInference(models_dir=str(models_dir), device="cpu", auto_download=False)
    app = create_app()
    app.state.rvc = rvc
    client = TestClient(app)

    # Health & models
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["device"] == "cpu"
    assert client.get("/models").json() == {"models": []}

    # Params GET/POST
    resp = client.post("/params", json={"params": {"f0up_key": 3, "f0method": "rmvpe"}})
    assert resp.status_code == 200
    params = client.get("/params").json()
    assert params["f0up_key"] == 3
    assert params["f0method"] == "rmvpe"

    # Convert without loaded model -> 400
    b64_wav = base64.b64encode(_make_wav_bytes()).decode()
    assert client.post("/convert", json={"audio_data": b64_wav}).status_code == 400

    # Upload valid model zip
    good_zip = io.BytesIO()
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("demo_voice/demo_voice.pth", b"fake-pth")
    good_zip.seek(0)
    resp = client.post(
        "/upload_model",
        files={"file": ("demo_voice.zip", good_zip.getvalue(), "application/zip")},
    )
    assert resp.status_code == 200
    assert client.get("/models").json() == {"models": ["demo_voice"]}

    # Upload malicious Zip Slip archive -> 400
    evil_zip = io.BytesIO()
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.txt", b"nope")
    evil_zip.seek(0)
    resp = client.post(
        "/upload_model",
        files={"file": ("evil.zip", evil_zip.getvalue(), "application/zip")},
    )
    assert resp.status_code == 400
    assert not (tmp_path / "escape.txt").exists()

    # Load model (mocked) & convert via /convert and /convert_file
    rvc.vc.get_vc = MagicMock()
    rvc.vc.tgt_sr = 16000
    rvc.vc.vc_single = MagicMock(return_value=np.zeros(1600, dtype=np.int16))

    assert client.post("/models/demo_voice").status_code == 200
    assert client.post("/convert", json={"audio_data": "!!!not-base64!!!"}).status_code == 400

    resp = client.post("/convert", json={"audio_data": b64_wav})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"

    resp_file = client.post(
        "/convert_file",
        files={"file": ("sample.wav", _make_wav_bytes(), "audio/wav")},
    )
    assert resp_file.status_code == 200
    assert resp_file.headers["content-type"] == "audio/wav"

    # Set device (reloads current model on new device)
    with patch("rvc_python.modules.vc.modules.VC.get_vc"):
        assert client.post("/set_device", json={"device": "cpu:0"}).status_code == 200
    assert rvc.config.device == "cpu"
    assert rvc.config.is_half is False
    assert rvc.current_model == "demo_voice"
