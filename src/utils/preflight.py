"""Pre-flight environment, dependency, GPU/RAM/disk, and hardware profile checks."""

from __future__ import annotations

import importlib
import json
import platform
import shutil
import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.utils.config import REPO_ROOT, load_config

REQUIRED_MODULES: tuple[tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("pandas", "pandas"),
    ("pyarrow", "pyarrow"),
    ("PIL", "pillow"),
    ("tifffile", "tifffile"),
    ("yaml", "pyyaml"),
    ("tqdm", "tqdm"),
    ("psutil", "psutil"),
    ("requests", "requests"),
    ("sqlite3", "sqlite3 (stdlib)"),
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("timm", "timm"),
    ("segmentation_models_pytorch", "segmentation-models-pytorch"),
    ("einops", "einops"),
    ("huggingface_hub", "huggingface_hub"),
    ("lightgbm", "lightgbm"),
    ("xgboost", "xgboost"),
    ("sklearn", "scikit-learn"),
    ("shap", "shap"),
    ("matplotlib", "matplotlib"),
    ("pytest", "pytest"),
)


@dataclass(frozen=True)
class HardwareReport:
    """Measured runtime hardware resources and resolved Active-Fire DL+ML hardware profile."""

    python_version: str
    platform_system: str
    cpu_count: int
    ram_total_gb: float
    ram_available_gb: float
    disk_free_gb: float
    cuda_available: bool
    gpu_name: str | None
    vram_total_gb: float | None
    vram_free_gb: float | None
    hardware_profile: str
    disk_ready_for_ingestion: bool
    disk_ready_steady_state: bool


def select_hardware_profile(cuda_available: bool, vram_free_gb: float | None) -> str:
    """Map CUDA availability and free VRAM capacity to the documented hardware profile."""
    cfg = load_config()
    runtime_cfg = cfg.get("runtime", {})
    t4_min_free = float(runtime_cfg.get("vram_t4_min_free_gb", 12.0))
    small_min_free = float(runtime_cfg.get("vram_small_gpu_min_free_gb", 4.0))

    if not cuda_available or vram_free_gb is None or vram_free_gb < small_min_free:
        return "cpu_tabular_uq"
    if vram_free_gb >= t4_min_free:
        return "gpu_t4_fp16"
    return "gpu_small_crop_fp16"


def check_required_packages() -> dict[str, str]:
    """Import every required runtime/test module and return its version string."""
    versions: dict[str, str] = {}
    missing: list[str] = []
    for import_name, dist_label in REQUIRED_MODULES:
        try:
            module = importlib.import_module(import_name)
        except Exception as exc:  # pragma: no cover - surfaced explicitly in test/CLI
            missing.append(f"{dist_label} ({import_name}): {exc}")
            continue
        version = getattr(module, "__version__", getattr(module, "sqlite_version", "stdlib"))
        versions[dist_label] = str(version)

    if missing:
        raise RuntimeError("Missing or broken required packages:\n  - " + "\n  - ".join(missing))
    return versions


def inspect_hardware(repo_root: Path = REPO_ROOT) -> HardwareReport:
    """Probe CPU, RAM, disk, and CUDA/VRAM resources without modifying state."""
    import psutil
    import torch

    cfg = load_config()
    runtime_cfg = cfg.get("runtime", {})
    min_ingest_gb = float(runtime_cfg.get("min_disk_free_ingestion_gb", 25.0))
    min_steady_gb = float(runtime_cfg.get("min_disk_free_steady_gb", 10.0))

    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(repo_root)
    disk_free_gb = round(disk.free / (1024**3), 2)

    cuda_available = bool(torch.cuda.is_available())
    gpu_name: str | None = None
    vram_total_gb: float | None = None
    vram_free_gb: float | None = None

    if cuda_available:
        device_idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device_idx)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device_idx)
        gpu_name = props.name
        vram_total_gb = round(total_bytes / (1024**3), 2)
        vram_free_gb = round(free_bytes / (1024**3), 2)

    profile = select_hardware_profile(cuda_available, vram_free_gb)
    return HardwareReport(
        python_version=platform.python_version(),
        platform_system=f"{platform.system()} {platform.release()}",
        cpu_count=psutil.cpu_count(logical=True) or 1,
        ram_total_gb=round(vm.total / (1024**3), 2),
        ram_available_gb=round(vm.available / (1024**3), 2),
        disk_free_gb=disk_free_gb,
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        vram_total_gb=vram_total_gb,
        vram_free_gb=vram_free_gb,
        hardware_profile=profile,
        disk_ready_for_ingestion=disk_free_gb >= min_ingest_gb,
        disk_ready_steady_state=disk_free_gb >= min_steady_gb,
    )


def run_preflight() -> dict[str, Any]:
    """Verify package imports and return structured hardware & version telemetry."""
    if sys.version_info < (3, 10) or sys.version_info >= (3, 13):
        raise RuntimeError(
            f"Expected Python 3.10–3.12 (3.10/3.11 recommended per ENVIRONMENT_AND_EXECUTION_GUIDE.md), got {platform.python_version()}"
        )
    if sys.version_info >= (3, 12):
        warnings.warn(
            f"Running on Python {platform.python_version()}; local reference environment is 3.11.18.",
            RuntimeWarning,
            stacklevel=2,
        )
    versions = check_required_packages()
    hardware = inspect_hardware()
    return {
        "hardware": asdict(hardware),
        "packages": versions,
    }


def main() -> int:
    """CLI entrypoint to print JSON pre-flight environment diagnostics."""
    report = run_preflight()
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
