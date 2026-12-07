"""Best-effort hardware evidence; unavailable values are null, not fabricated."""

import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def command(args):
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=20)
        return proc.stdout.strip() if proc.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def hardware_summary(drive: Path) -> dict:
    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "cpu": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "ram_total_bytes": None,
        "ram_free_bytes": None,
        "gpus": [],
        "gpu_count": None,
        "cuda_driver_version": None,
        "cuda_runtime_version": None,
        "torch_version": None,
        "torch_cuda_available": None,
        "disk_free_bytes": shutil.disk_usage(drive).free,
        "notes": [],
    }
    if platform.system() == "Windows":
        script = (
            "$o=Get-CimInstance Win32_OperatingSystem; "
            "$c=Get-CimInstance Win32_Processor; "
            "$g=Get-CimInstance Win32_VideoController; "
            "@{cpu=@($c.Name); ram_total=([long]$o.TotalVisibleMemorySize*1024); "
            "ram_free=([long]$o.FreePhysicalMemory*1024); "
            "gpus=@($g | Select-Object Name,AdapterRAM,DriverVersion)} | ConvertTo-Json -Depth 4"
        )
        raw = command(["powershell", "-NoProfile", "-Command", script])
        if raw:
            data = json.loads(raw)
            result.update(
                cpu=data["cpu"],
                ram_total_bytes=data["ram_total"],
                ram_free_bytes=data["ram_free"],
                gpu_count=len(data["gpus"]),
            )
            result["gpus"] = [
                {
                    "name": g["Name"],
                    "vram_bytes": None,
                    "os_reported_adapter_ram_bytes": g["AdapterRAM"],
                    "driver_version": g["DriverVersion"],
                }
                for g in data["gpus"]
            ]
            result["notes"].append(
                "WMI AdapterRAM is not reliable dedicated VRAM, especially for integrated GPUs."
            )
    smi = command(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if smi:
        devices = [line.split(", ") for line in smi.splitlines()]
        result["nvidia_gpus"] = [
            {"name": d[0], "vram_bytes": int(float(d[1]) * 1024**2), "driver_version": d[2]}
            for d in devices
        ]
        raw_smi = command(["nvidia-smi"]) or ""
        match = re.search(r"CUDA Version: ([0-9.]+)", raw_smi)
        result["cuda_driver_version"] = match.group(1) if match else None
        result["notes"].append(
            "CUDA driver version is a supported API ceiling, not installed toolkit version."
        )
    else:
        result["notes"].append(
            "nvidia-smi unavailable or failed; CUDA driver capability unverified."
        )
    if importlib.util.find_spec("torch"):
        try:
            import torch

            result.update(
                torch_version=torch.__version__,
                cuda_runtime_version=torch.version.cuda,
                torch_cuda_available=torch.cuda.is_available(),
            )
        except Exception as error:
            result["notes"].append("torch import failed: " + type(error).__name__)
    else:
        result["notes"].append(
            "PyTorch is not installed in the inspection environment; CUDA check not executed."
        )
    return result
