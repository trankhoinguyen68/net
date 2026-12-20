from __future__ import annotations

import os
import platform
import subprocess
import sys
from contextlib import nullcontext
from dataclasses import dataclass
from functools import lru_cache

import torch


@dataclass(frozen=True)
class RuntimePlan:
    """How this process should run a model on the machine it is actually on."""

    device: str
    backend: str
    torch_device: str
    yolo_device: str
    precision: str
    amp: bool
    half: bool
    tf32: bool
    gpu_index: int | None
    gpu_count: int
    compute_capability: str | None
    name: str
    vram_gb: float | None
    note: str


def _mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    is_available = getattr(mps, "is_available", None) if mps is not None else None
    return callable(is_available) and bool(is_available())


def _is_rocm() -> bool:
    hip = getattr(getattr(torch, "version", None), "hip", None)
    return bool(hip)


def pick_device() -> str:
    """Return cuda, then Apple MPS, otherwise cpu. ROCm uses the CUDA API, so it stays cuda."""
    if torch.cuda.is_available():
        return "cuda"
    if _mps_available():
        return "mps"
    return "cpu"


def runtime_plan() -> RuntimePlan:
    kind = pick_device()
    if kind == "cuda":
        return _cuda_plan()
    if kind == "mps":
        return _mps_plan()
    return _cpu_plan()


def torch_device(kind: str | None = None) -> str:
    if kind in {"cpu", "mps"}:
        return kind
    plan = runtime_plan()
    if kind is None or kind == plan.device:
        return plan.torch_device
    if kind == "cuda":
        return "cuda:0"
    return "cpu"


def yolo_device(kind: str | None = None) -> str:
    if kind in {"cpu", "mps"}:
        return kind
    plan = runtime_plan()
    if kind is None or kind == plan.device:
        return plan.yolo_device
    if kind == "cuda":
        return "0"
    return "cpu"


def dataloader_workers(kind: str | None = None) -> int:
    kind = kind or pick_device()
    if kind in {"cpu", "mps"}:
        return 0
    return 2


def use_amp(kind: str | None = None) -> bool:
    if kind is None:
        return runtime_plan().amp
    if kind != "cuda":
        return False
    if torch.cuda.is_available():
        return runtime_plan().amp
    return True


def use_half(kind: str | None = None) -> bool:
    """Ultralytics `half` is fp16. Pascal and MPS stay off. Ampere still uses fp16 for YOLO."""
    if kind in {None, "cuda"}:
        return runtime_plan().half
    return False


def autocast_dtype(kind: str | None = None):
    if kind not in {None, "cuda"}:
        return None
    plan = runtime_plan()
    if kind not in {None, plan.device} or not plan.amp:
        return None
    if plan.precision == "bf16":
        return torch.bfloat16
    if plan.precision == "fp16":
        return torch.float16
    return None


def cpu_threads() -> int:
    return max(1, min(8, os.cpu_count() or 1))


def configure(plan: RuntimePlan | None = None) -> RuntimePlan:
    """Apply backend flags once per call. Safe to call on every health check."""
    plan = plan or runtime_plan()
    if plan.backend == "mps":
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    if plan.device == "cpu":
        torch.set_num_threads(cpu_threads())
    if plan.backend in {"cuda", "rocm"}:
        torch.backends.cudnn.benchmark = True
        matmul = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
        if matmul is not None and hasattr(matmul, "allow_tf32"):
            matmul.allow_tf32 = plan.tf32
        cudnn = getattr(torch.backends, "cudnn", None)
        if cudnn is not None and hasattr(cudnn, "allow_tf32"):
            cudnn.allow_tf32 = plan.tf32
    return plan


def _cuda_plan() -> RuntimePlan:
    count = int(torch.cuda.device_count() or 1)
    index, props = _best_cuda(count)
    major = int(getattr(props, "major", 0) or 0)
    minor = int(getattr(props, "minor", 0) or 0)
    capability = f"{major}.{minor}" if major else None
    total = getattr(props, "total_memory", None)
    vram = round(total / (1024 ** 3), 2) if total else None
    backend = "rocm" if _is_rocm() else "cuda"
    try:
        name = torch.cuda.get_device_name(index)
    except Exception:
        name = "ROCm" if backend == "rocm" else "CUDA"
    precision, amp, half, tf32, note = _precision(backend, major, index if count > 1 else None)
    return RuntimePlan(
        device="cuda",
        backend=backend,
        torch_device=f"cuda:{index}",
        yolo_device=str(index),
        precision=precision,
        amp=amp,
        half=half,
        tf32=tf32,
        gpu_index=index,
        gpu_count=count,
        compute_capability=capability,
        name=name or backend,
        vram_gb=vram,
        note=note,
    )


def _best_cuda(count: int):
    best_index = 0
    best_props = torch.cuda.get_device_properties(0)
    best_mem = int(getattr(best_props, "total_memory", 0) or 0)
    for index in range(1, count):
        props = torch.cuda.get_device_properties(index)
        mem = int(getattr(props, "total_memory", 0) or 0)
        if mem > best_mem:
            best_index = index
            best_props = props
            best_mem = mem
    return best_index, best_props


def _precision(backend: str, major: int, index: int | None = None) -> tuple[str, bool, bool, bool, str]:
    if backend == "rocm":
        return "fp16", True, True, False, "AMD ROCm, fp16. PyTorch bản ROCm dùng API CUDA."
    if major >= 8:
        bf16 = False
        try:
            # PyTorch probes the calling thread's current device, not necessarily
            # the one selected by _best_cuda. Restore that device on exit.
            with torch.cuda.device(index) if index is not None else nullcontext():
                bf16 = bool(torch.cuda.is_bf16_supported())
        except Exception:
            bf16 = False
        if bf16:
            return (
                "bf16",
                True,
                True,
                True,
                "Ampere trở lên: torchvision dùng bf16, YOLO dùng fp16, TF32 bật.",
            )
        return "fp16", True, True, True, "GPU đời mới, fp16 và TF32."
    if major >= 7:
        return "fp16", True, True, False, "Volta hoặc Turing: fp16."
    if major > 0:
        return "fp32", False, False, False, "Pascal hoặc cũ hơn: giữ fp32 vì fp16 chậm."
    return "fp16", True, True, False, "Không đọc được compute capability, dùng fp16."


def _mps_plan() -> RuntimePlan:
    return RuntimePlan(
        device="mps",
        backend="mps",
        torch_device="mps",
        yolo_device="mps",
        precision="fp32",
        amp=False,
        half=False,
        tf32=False,
        gpu_index=0,
        gpu_count=1,
        compute_capability=None,
        name=_mps_name(),
        vram_gb=None,
        note="Apple Silicon qua MPS, fp32. Phép chưa có trên MPS sẽ chạy CPU.",
    )


def _cpu_plan() -> RuntimePlan:
    note = ""
    if sys.platform == "darwin":
        note = "Mac Intel không có MPS, chạy CPU."
    return RuntimePlan(
        device="cpu",
        backend="cpu",
        torch_device="cpu",
        yolo_device="cpu",
        precision="fp32",
        amp=False,
        half=False,
        tf32=False,
        gpu_index=None,
        gpu_count=0,
        compute_capability=None,
        name=_cpu_name(),
        vram_gb=None,
        note=note,
    )


@lru_cache(maxsize=1)
def _cpu_name() -> str:
    if sys.platform == "linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                timeout=2,
            ).strip()
            if out:
                return out
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or "CPU"


@lru_cache(maxsize=1)
def _mps_name() -> str:
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                timeout=2,
            ).strip()
            if out:
                return f"{out} (MPS)"
        except (OSError, subprocess.SubprocessError):
            pass
    return "Apple MPS"


def _ram_gb() -> float:
    if sys.platform == "linux":
        try:
            with open("/proc/meminfo", encoding="utf-8") as handle:
                for line in handle:
                    if line.startswith("MemTotal:"):
                        kb = float(line.split()[1])
                        return round(kb / (1024 ** 2), 2)
        except OSError:
            pass
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2)
            return round(int(out.strip()) / (1024 ** 3), 2)
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    if sys.platform == "win32":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(status.ullTotalPhys / (1024 ** 3), 2)
        except (AttributeError, OSError):
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        return round((pages * size) / (1024 ** 3), 2)
    except (OSError, ValueError, AttributeError):
        return 0.0


def device_info() -> dict:
    plan = configure()
    return {
        "device": plan.device,
        "device_name": plan.name or plan.device,
        "vram_gb": plan.vram_gb,
        "ram_gb": _ram_gb(),
        "backend": plan.backend,
        "precision": plan.precision,
        "gpu_index": plan.gpu_index,
        "gpu_count": plan.gpu_count,
        "compute_capability": plan.compute_capability,
        "note": plan.note,
    }
