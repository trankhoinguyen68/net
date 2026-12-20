from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from net.device import dataloader_workers, device_info, pick_device, runtime_plan, use_amp, use_half


class PickDeviceTests(unittest.TestCase):
    def test_cuda_wins_over_mps(self) -> None:
        with (
            patch("net.device.torch.cuda.is_available", return_value=True),
            patch("net.device.torch.backends.mps.is_available", return_value=True),
        ):
            self.assertEqual(pick_device(), "cuda")

    def test_mps_when_cuda_missing(self) -> None:
        with (
            patch("net.device.torch.cuda.is_available", return_value=False),
            patch("net.device.torch.backends.mps.is_available", return_value=True),
        ):
            self.assertEqual(pick_device(), "mps")

    def test_cpu_when_neither(self) -> None:
        with (
            patch("net.device.torch.cuda.is_available", return_value=False),
            patch("net.device.torch.backends.mps.is_available", return_value=False),
        ):
            self.assertEqual(pick_device(), "cpu")

    def test_cpu_when_mps_backend_missing(self) -> None:
        with (
            patch("net.device.torch.cuda.is_available", return_value=False),
            patch("net.device.torch.backends.mps", None),
        ):
            self.assertEqual(pick_device(), "cpu")

    def test_workers_and_amp(self) -> None:
        self.assertEqual(dataloader_workers("cpu"), 0)
        self.assertEqual(dataloader_workers("mps"), 0)
        self.assertGreater(dataloader_workers("cuda"), 0)
        self.assertFalse(use_amp("cpu"))
        self.assertFalse(use_amp("mps"))
        if torch.cuda.is_available():
            self.assertEqual(use_amp("cuda"), runtime_plan().amp)
        else:
            self.assertTrue(use_amp("cuda"))

    def test_pascal_stays_fp32(self) -> None:
        props = _Props(6, 1, 8 * 1024 ** 3)
        with _cuda(props):
            plan = runtime_plan()
            self.assertEqual(plan.device, "cuda")
            self.assertEqual(plan.backend, "cuda")
            self.assertEqual(plan.precision, "fp32")
            self.assertFalse(plan.half)
            self.assertFalse(plan.amp)
            self.assertFalse(use_half())
            self.assertFalse(use_amp())

    def test_turing_uses_fp16(self) -> None:
        props = _Props(7, 5, 8 * 1024 ** 3)
        with _cuda(props):
            plan = runtime_plan()
            self.assertEqual(plan.precision, "fp16")
            self.assertTrue(plan.half)
            self.assertTrue(plan.amp)
            self.assertFalse(plan.tf32)
            self.assertEqual(plan.compute_capability, "7.5")

    def test_ampere_uses_bf16_and_tf32(self) -> None:
        props = _Props(8, 9, 24 * 1024 ** 3)
        with _cuda(props, bf16=True):
            plan = runtime_plan()
            self.assertEqual(plan.precision, "bf16")
            self.assertTrue(plan.half)
            self.assertTrue(plan.tf32)
            self.assertEqual(plan.yolo_device, "0")

    def test_picks_the_gpu_with_more_memory(self) -> None:
        small = _Props(8, 6, 8 * 1024 ** 3)
        large = _Props(8, 9, 24 * 1024 ** 3)
        with _cuda([small, large], bf16=True):
            plan = runtime_plan()
            self.assertEqual(plan.gpu_index, 1)
            self.assertEqual(plan.gpu_count, 2)
            self.assertEqual(plan.torch_device, "cuda:1")
            self.assertEqual(plan.yolo_device, "1")
            self.assertEqual(plan.vram_gb, 24.0)

    def test_rocm_reports_its_own_backend(self) -> None:
        props = _Props(9, 0, 16 * 1024 ** 3)
        with _cuda(props, hip="6.2"):
            plan = runtime_plan()
            self.assertEqual(pick_device(), "cuda")
            self.assertEqual(plan.backend, "rocm")
            self.assertEqual(plan.precision, "fp16")
            self.assertIn("ROCm", plan.note)

    def test_mps_enables_cpu_fallback(self) -> None:
        with (
            patch("net.device.torch.cuda.is_available", return_value=False),
            patch("net.device._mps_available", return_value=True),
            patch.dict("os.environ", {}, clear=False),
        ):
            from net.device import configure

            plan = configure()
            self.assertEqual(plan.backend, "mps")
            self.assertEqual(plan.precision, "fp32")
            self.assertFalse(plan.half)
            self.assertEqual(__import__("os").environ.get("PYTORCH_ENABLE_MPS_FALLBACK"), "1")

    def test_real_machine(self) -> None:
        kind = pick_device()
        info = device_info()
        self.assertIn(kind, {"cpu", "cuda", "mps"})
        self.assertEqual(info["device"], kind)
        self.assertTrue(info["device_name"])
        self.assertIsInstance(info["ram_gb"], float)
        self.assertGreater(info["ram_gb"], 0)
        if kind == "cuda":
            self.assertIsNotNone(info["vram_gb"])
            self.assertGreater(info["vram_gb"], 0)
        else:
            self.assertIsNone(info["vram_gb"])
        self.assertIn(info["precision"], {"fp32", "fp16", "bf16"})
        self.assertIn(info["backend"], {"cpu", "cuda", "rocm", "mps"})


class _Props:
    def __init__(self, major: int, minor: int, total: int) -> None:
        self.major = major
        self.minor = minor
        self.total_memory = total


class _Cuda:
    def __init__(self, props: _Props | list[_Props], *, bf16: bool = False, hip: str | None = None) -> None:
        self.props = props if isinstance(props, list) else [props]
        self.bf16 = bf16
        self.hip = hip

    def __enter__(self):
        self._patches = [
            patch("net.device.torch.cuda.is_available", return_value=True),
            patch("net.device.torch.cuda.device_count", return_value=len(self.props)),
            patch(
                "net.device.torch.cuda.get_device_properties",
                side_effect=lambda index: self.props[index],
            ),
            patch("net.device.torch.cuda.get_device_name", return_value="Test GPU"),
            patch("net.device.torch.cuda.is_bf16_supported", return_value=self.bf16),
            patch("net.device.torch.version.hip", self.hip),
        ]
        for item in self._patches:
            item.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        for item in reversed(self._patches):
            item.stop()
        return False


def _cuda(props, *, bf16: bool = False, hip: str | None = None) -> _Cuda:
    return _Cuda(props, bf16=bf16, hip=hip)


if __name__ == "__main__":
    unittest.main()
