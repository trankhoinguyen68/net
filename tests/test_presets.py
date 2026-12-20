from __future__ import annotations

import unittest

from net.presets import resolve_hyperparams


class PresetTests(unittest.TestCase):
    def test_fast_is_small_on_every_device(self) -> None:
        for device in ("cpu", "mps", "cuda"):
            for task in ("classify", "detect"):
                chosen = resolve_hyperparams(
                    preset="fast",
                    device=device,
                    task=task,
                    epochs=99,
                    batch=64,
                    imgsz=640,
                    lr=None,
                )
                self.assertEqual(chosen["epochs"], 1)
                self.assertEqual(chosen["batch"], 2)
                self.assertEqual(chosen["imgsz"], 128)

    def test_standard_batch_follows_device(self) -> None:
        self.assertEqual(
            resolve_hyperparams(
                preset="standard", device="cuda", task="detect", epochs=None, batch=None, imgsz=None, lr=None
            )["batch"],
            8,
        )
        self.assertEqual(
            resolve_hyperparams(
                preset="standard", device="mps", task="detect", epochs=None, batch=None, imgsz=None, lr=None
            )["batch"],
            4,
        )
        cpu = resolve_hyperparams(
            preset="standard", device="cpu", task="classify", epochs=None, batch=None, imgsz=None, lr=None
        )
        self.assertEqual(cpu["epochs"], 5)
        self.assertEqual(cpu["imgsz"], 320)
        self.assertEqual(cpu["batch"], 2)

    def test_custom_uses_body(self) -> None:
        chosen = resolve_hyperparams(
            preset="custom",
            device="cpu",
            task="classify",
            epochs=3,
            batch=4,
            imgsz=160,
            lr=0.02,
        )
        self.assertEqual(chosen, {"epochs": 3, "batch": 4, "imgsz": 160, "lr": 0.02})


if __name__ == "__main__":
    unittest.main()
