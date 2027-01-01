import logging
import os

import requests

logger = logging.getLogger(__name__)

BASE_MODEL_FILES = {
    "hubert_base.pt": "https://huggingface.co/Daswer123/RVC_Base/resolve/main/hubert_base.pt",
    "rmvpe.pt": "https://huggingface.co/Daswer123/RVC_Base/resolve/main/rmvpe.pt",
    "rmvpe.onnx": "https://huggingface.co/Daswer123/RVC_Base/resolve/main/rmvpe.onnx",
}


def download_rvc_models(this_dir, timeout=60):
    folder = os.path.join(this_dir, "base_model")
    os.makedirs(folder, exist_ok=True)

    for filename, url in BASE_MODEL_FILES.items():
        file_path = os.path.join(folder, filename)
        if os.path.exists(file_path):
            continue

        logger.info("Base model %s not found, downloading from %s", filename, url)
        tmp_path = f"{file_path}.part"
        try:
            with requests.get(url, stream=True, timeout=timeout) as response:
                response.raise_for_status()
                with open(tmp_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            os.replace(tmp_path, file_path)
            logger.info("Base model %s downloaded successfully.", filename)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise
