from __future__ import annotations

import io
import os
import tempfile
import unittest

from PIL import Image

if "NET_DATA" not in os.environ:
    os.environ["NET_DATA"] = tempfile.mkdtemp(prefix="net-mcu-")

from net import db  # noqa: E402
from net.catalog import download, runner_of  # noqa: E402
from net.datasets import add_images, create_empty_dataset, set_labels  # noqa: E402
from net.mcu import build, describe, export_onnx, train  # noqa: E402
from net.paths import data_dir  # noqa: E402
from net.runners import InferOptions, predict  # noqa: E402


def _png(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), color).save(buf, format="PNG")
    return buf.getvalue()


class McuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        db.init_db()

    def test_shapes_match_the_grid(self) -> None:
        for arch, image_size, grid in (
            ("mcu-cls-pico", 96, None),
            ("mcu-cls-nano", 96, None),
            ("mcu-det-pico", 96, 12),
            ("mcu-det-nano", 160, 20),
        ):
            model = build(arch, 3)
            out = model(torch_zeros(image_size))
            if grid is None:
                self.assertEqual(tuple(out.shape), (1, 3), arch)
            else:
                self.assertEqual(tuple(out.shape), (1, 3, grid, grid), arch)
            info = describe(arch)
            assert info is not None
            self.assertEqual(info["imgsz"], image_size)

    def test_download_train_export_and_infer(self) -> None:
        classify = download("mcu-cls-pico")
        self.assertTrue(classify["installed"])
        self.assertEqual(classify["family"], "mcu")
        detect = download("mcu-det-pico")
        self.assertTrue(detect["installed"])
        self.addCleanup(lambda: db.delete_model("mcu-cls-pico"))
        self.addCleanup(lambda: db.delete_model("mcu-det-pico"))

        cls_id = _dataset("classify")
        _image(cls_id, (220, 20, 20), [{"class_name": "do"}])
        _image(cls_id, (20, 20, 220), [{"class_name": "xanh"}])
        det_id = _dataset("detect")
        _image(
            det_id,
            (20, 20, 20),
            [{"class_name": "hop", "x": 0.2, "y": 0.3, "w": 0.4, "h": 0.3}],
        )
        _image(
            det_id,
            (30, 30, 30),
            [{"class_name": "hop", "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2}],
        )

        cls_row = db.get_model("mcu-cls-pico")
        det_row = db.get_model("mcu-det-pico")
        assert cls_row is not None and det_row is not None
        run = {"id": "mcu-unit", "device": "cpu", "batch": 2, "epochs": 1, "lr": 0.05, "imgsz": 640}
        cls_path, cls_names, cls_size = train(run, cls_row, db.get_dataset(cls_id))
        self.assertEqual(cls_names, ["do", "xanh"])
        self.assertEqual(cls_size, 96)
        self.assertTrue(cls_path.is_file())
        det_run = dict(run, id="mcu-unit-det", lr=0.05)
        det_path, det_names, det_size = train(det_run, det_row, db.get_dataset(det_id))
        self.assertEqual(det_names, ["hop"])
        self.assertEqual(det_size, 96)
        self.assertEqual(runner_of({"id": "trained-mcu", "task": "detect", "arch": "mcu-det-pico"}), "mcu")

        onnx_path = data_dir() / "mcu-pico.onnx"
        export_onnx(cls_path, onnx_path, 96)
        self.assertGreater(onnx_path.stat().st_size, 500)
        with self.assertRaises(ValueError):
            export_onnx(det_path, data_dir() / "bad.onnx", 100)

        image = Image.new("RGB", (40, 30), (180, 10, 10))
        _boxes, scores = predict(
            {"id": "mcu-cls-pico", "task": "classify", "path": str(cls_path), "arch": "mcu-cls-pico"},
            image,
            "cpu",
            InferOptions(conf=0.0, max_det=5),
        )
        self.assertTrue(scores)
        self.assertIn(scores[0]["label"], {"do", "xanh"})
        boxes, _scores = predict(
            {"id": "mcu-det-pico", "task": "detect", "path": str(det_path), "arch": "mcu-det-pico"},
            image,
            "cpu",
            InferOptions(conf=0.0, max_det=4),
        )
        self.assertEqual(len(boxes), 4)
        self.assertTrue(all(0 <= box["x"] <= 1 and 0 < box["w"] <= 1 for box in boxes))


def torch_zeros(size: int):
    import torch

    return torch.zeros(1, 3, size, size)


def _dataset(task: str) -> str:
    created = create_empty_dataset(f"mcu-{task}", task)
    return created["id"]


def _image(dataset_id: str, color: tuple[int, int, int], labels: list[dict]) -> None:
    uploaded = add_images(dataset_id, [("a.png", _png(color))])
    set_labels(dataset_id, uploaded["images"][0]["id"], labels)


if __name__ == "__main__":
    unittest.main()
