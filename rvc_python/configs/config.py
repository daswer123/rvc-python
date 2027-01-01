import json
import logging
import os
from multiprocessing import cpu_count

import torch

try:
    import intel_extension_for_pytorch as ipex  # pylint: disable=import-error, unused-import

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        from rvc_python.modules.ipex import ipex_init

        ipex_init()
except Exception:  # pylint: disable=broad-exception-caught
    pass

logger = logging.getLogger(__name__)

version_config_list = [
    "v1/32k.json",
    "v1/40k.json",
    "v1/48k.json",
    "v2/48k.json",
    "v2/32k.json",
]


class Config:
    def __init__(self, lib_dir, device, is_dml=False):
        self.lib_dir = lib_dir
        self.device = str(device)
        self.is_half = not self.device.startswith("cpu")
        self.use_jit = False
        self.n_cpu = 0
        self.gpu_name = None
        self.json_config = self.load_config_json()
        self.gpu_mem = None
        self.dml = is_dml
        self.instead = ""
        self.x_pad, self.x_query, self.x_center, self.x_max = self.device_config()

    def load_config_json(self) -> dict:
        d = {}
        for config_file in version_config_list:
            config_path = os.path.join(self.lib_dir, "configs", config_file)
            with open(config_path, "r", encoding="utf-8") as f:
                d[config_file] = json.load(f)
        return d

    @staticmethod
    def has_mps() -> bool:
        if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            return False
        try:
            torch.zeros(1).to(torch.device("mps"))
            return True
        except Exception:
            return False

    @staticmethod
    def has_xpu() -> bool:
        return hasattr(torch, "xpu") and torch.xpu.is_available()

    def use_fp32_config(self):
        for config_file in version_config_list:
            self.json_config[config_file]["train"]["fp16_run"] = False

    def device_config(self) -> tuple:
        if self.device.startswith("cpu"):
            logger.info("Using CPU device")
            self.device = "cpu"
            self.is_half = False
            self.use_fp32_config()
        elif self.device.startswith("cuda") and torch.cuda.is_available():
            if self.has_xpu():
                self.device = self.instead = "xpu:0"
                self.is_half = True

            if ":" in self.device:
                i_device = int(self.device.split(":")[-1])
            else:
                i_device = 0

            self.gpu_name = torch.cuda.get_device_name(i_device)
            if (
                ("16" in self.gpu_name and "V100" not in self.gpu_name.upper())
                or "P40" in self.gpu_name.upper()
                or "P10" in self.gpu_name.upper()
                or "1060" in self.gpu_name
                or "1070" in self.gpu_name
                or "1080" in self.gpu_name
            ):
                logger.info("Found GPU %s, force to fp32", self.gpu_name)
                self.is_half = False
                self.use_fp32_config()
            else:
                logger.info("Found GPU %s", self.gpu_name)
            self.gpu_mem = int(
                torch.cuda.get_device_properties(i_device).total_memory
                / 1024
                / 1024
                / 1024
                + 0.4
            )
        elif self.has_mps() and (self.device.startswith("mps") or not torch.cuda.is_available()):
            logger.info("Using MPS device")
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            self.device = self.instead = "mps"
            self.is_half = False
            self.use_fp32_config()
        elif self.has_xpu():
            logger.info("Using XPU device")
            self.device = self.instead = "xpu:0"
            self.is_half = True
        else:
            logger.info("No supported GPU found, using CPU")
            self.device = self.instead = "cpu"
            self.is_half = False
            self.use_fp32_config()

        if self.n_cpu == 0:
            self.n_cpu = cpu_count()

        if self.is_half:
            # 6G VRAM profile
            x_pad = 3
            x_query = 10
            x_center = 60
            x_max = 65
        else:
            # 5G VRAM / CPU profile
            x_pad = 1
            x_query = 6
            x_center = 38
            x_max = 41

        if self.gpu_mem is not None and self.gpu_mem <= 4:
            x_pad = 1
            x_query = 5
            x_center = 30
            x_max = 32

        if self.dml:
            logger.info("Use DirectML instead")
            import torch_directml

            self.device = torch_directml.device(torch_directml.default_device())
            self.is_half = False
        elif self.instead:
            logger.info("Use %s instead", self.instead)

        logger.info("is_half:%s, device:%s", self.is_half, self.device)
        return x_pad, x_query, x_center, x_max
