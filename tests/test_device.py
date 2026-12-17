from __future__ import annotations

import unittest
from unittest.mock import patch

from net.device import dataloader_workers, device_info, pick_device, use_amp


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
        self.assertTrue(use_amp("cuda"))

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


if __name__ == "__main__":
    unittest.main()
