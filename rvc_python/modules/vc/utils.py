import os

import torch

from rvc_python.lib.torch_utils import allow_unsafe_torch_load


def get_index_path_from_model(sid):
    index_root = os.getenv("index_root")
    if not index_root:
        return ""
    return next(
        (
            f
            for f in [
                os.path.join(root, name)
                for root, _, files in os.walk(index_root, topdown=False)
                for name in files
                if name.endswith(".index") and "trained" not in name
            ]
            if sid.split(".")[0] in f
        ),
        "",
    )


def load_hubert(config, lib_dir):
    try:
        from fairseq import checkpoint_utils
        from fairseq.data.dictionary import Dictionary
    except ImportError as exc:
        raise ImportError(
            "fairseq is required to load hubert_base.pt. "
            "On Python 3.10 install `fairseq==0.12.2`; on Python 3.11+ install a patched fork, "
            "e.g. `pip install git+https://github.com/One-sixth/fairseq.git`."
        ) from exc

    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([Dictionary])

    hubert_path = os.path.join(lib_dir, "base_model", "hubert_base.pt")
    with allow_unsafe_torch_load():
        models, _, _ = checkpoint_utils.load_model_ensemble_and_task(
            [hubert_path],
            suffix="",
        )
    hubert_model = models[0]
    hubert_model = hubert_model.to(config.device)
    if config.is_half:
        hubert_model = hubert_model.half()
    else:
        hubert_model = hubert_model.float()
    return hubert_model.eval()
