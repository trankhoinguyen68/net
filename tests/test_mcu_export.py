import json
import os
import shutil
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from net import db, mcu, packages
from net.util import now_iso


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, NET_DATA=str(self.root)))
        self.enterContext(patch.object(db, "_conn", None))
        db.init_db()
        self.addCleanup(db._conn.close)
        self.enterContext(patch.object(packages, "_packages", {}))
        self.enterContext(patch.object(packages.get_packager(), "submit", packages.execute_package))

    def checkpoint(self, arch):
        spec = mcu.describe(arch)
        size = spec["imgsz"]
        labels = ['đỏ"\\', "blue", "third"]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(37)
            model = mcu.build(arch, len(labels)).eval()
            for layer in model.modules():
                if isinstance(layer, torch.nn.GroupNorm):
                    layer.weight.data.uniform_(0.7, 1.2)
                    layer.bias.data.uniform_(-0.2, 0.2)
        path = self.root / "model.pt"
        mcu.save_mcu(path, model, arch, labels, size)
        db.save_model(dict(id="trained-test", name="test", arch=arch, task=spec["task"], source="trained",
                           size_mb=0.1, path=str(path), classes=labels, imgsz=size, device_ready=True,
                           created_at=now_iso()))
        rgb = (np.arange(size * size * 3) * 37 + 11).astype(np.uint8).reshape(size, size, 3)
        x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255
        return model, x

    def export(self, fmt, labels=True):
        job = packages.create_package(model_id="trained-test", fmt=fmt, imgsz=640, include_labels=labels)
        self.assertEqual(job["status"], "done", job.get("error"))
        return packages.package_file(job["id"])[0]

    def test_formats_and_labels(self):
        self.checkpoint("mcu-det-nano")
        with zipfile.ZipFile(self.export("mcu")) as archive:
            card = json.loads(archive.read("card.json"))
            self.assertEqual(card["output_shape"], [3, 20, 20])
            self.assertEqual(card["imgsz"], 160)
            self.assertEqual(card["estimated_ram_bytes"], 4 * (76800 + 204800 + 1200) + 76800)
            self.assertGreater(card["estimated_flash_bytes"], 10000)
            self.assertEqual(json.loads(archive.read("labels.json"))[0], 'đỏ"\\')
            self.assertIn(b"net_labels", archive.read("net_model.h"))
        with zipfile.ZipFile(self.export("mcu", labels=False)) as archive:
            self.assertNotIn("labels.json", archive.namelist())
            self.assertNotIn(b"net_labels", archive.read("net_model.h"))
        with zipfile.ZipFile(self.export("net")) as archive:
            self.assertEqual(json.loads(archive.read("card.json"))["grid"], 20)
            self.assertEqual(archive.read("weights.pt"), self.export("pt").read_bytes())
        row = db.get_model("trained-test")
        db.save_model(dict(row, arch="resnet18", task="classify"))
        with self.assertRaisesRegex(ValueError, "MCU"):
            self.export("mcu")

    @torch.no_grad()
    def test_onnx_logits(self):
        import onnx
        from onnx.reference import ReferenceEvaluator

        for arch in ("mcu-cls-pico", "mcu-det-nano"):
            with self.subTest(arch=arch):
                model, x = self.checkpoint(arch)
                graph = onnx.load(self.export("onnx"))
                onnx.checker.check_model(graph)
                actual, = ReferenceEvaluator(graph).run(None, {"input": x.numpy()})
                np.testing.assert_allclose(actual, model(x).numpy(), atol=3e-5, rtol=1e-4)

    @torch.no_grad()
    def test_compiled_logits(self):
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if cc:
            compiler = [cc]
        elif shutil.which("zig"):
            compiler = ["zig", "cc"]
        else:
            self.skipTest("C compiler not installed")
        for arch in mcu.architectures():
            with self.subTest(arch=arch):
                model, x = self.checkpoint(arch)
                with zipfile.ZipFile(self.export("mcu")) as archive:
                    archive.extractall(self.root)
                exe = self.root / "run.exe"
                subprocess.run([*compiler, "-std=c99", "-O2", "example.c", "-lm", "-o", str(exe)],
                               cwd=self.root, check=True, timeout=180)
                logits = np.array(subprocess.check_output([str(exe)]).split(), dtype=np.float32)
                expected = model(x).flatten().numpy()
                np.testing.assert_allclose(logits, expected, atol=0.08, rtol=0.02)
                # Isolate implementation error from lossy weight quantization.
                for layer in model.modules():
                    if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d)):
                        w = layer.weight.flatten(1)
                        step = w.abs().amax(1, keepdim=True) / 127
                        w.copy_((w / step).round() * step)
                np.testing.assert_allclose(logits, model(x).flatten().numpy(), atol=2e-5, rtol=1e-4)
