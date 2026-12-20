import io
import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from PIL import Image

from net import benchmark, device, inference, runners


class InferenceRuntimeTests(unittest.TestCase):
    def test_eviction_preserves_active_model_and_its_lock(self):
        cache = runners.ModelCache(capacity=1)
        first = {"id": "a", "path": __file__}
        second = dict(first, id="b")

        def load(row, _device):
            return runners._Loaded(Mock(), "mcu", [], None, 96, threading.Lock())

        with patch.object(runners, "_load_model", side_effect=load) as loader, ThreadPoolExecutor(2) as pool:
            active = cache.get(first, "cpu")
            model = active.model
            with active.lock:
                pool.submit(cache.get, second, "cpu").result(timeout=5)
                queued = pool.submit(cache.get, first, "cpu").result(timeout=5)
                self.assertIs(queued, active)
                self.assertIs(active.model, model)
                self.assertEqual(loader.call_count, 2)

    def test_yolo_receives_rgb_pil_for_both_tasks(self):
        image = Image.new("RGBA", (5, 4), (255, 2, 3, 255))
        model = Mock()
        model.predict.return_value = [SimpleNamespace(orig_shape=(4, 5), names={}, boxes=None, probs=None)]
        loaded = runners._Loaded(model, "ultralytics", [], None, 64, threading.Lock())
        for fn in (runners._ultra_classify, runners._ultra_detect):
            fn(loaded, image, "cpu", runners.InferOptions())
            source = model.predict.call_args.kwargs["source"]
            self.assertEqual(source.mode, "RGB")
            self.assertEqual(source.getpixel((0, 0)), (255, 2, 3))

    def test_torchvision_keeps_overlapping_classes(self):
        model = Mock(return_value=[{
            "boxes": torch.tensor([[0., 0., 5., 5.]] * 2),
            "labels": torch.tensor([1, 2]),
            "scores": torch.tensor([0.9, 0.8]),
        }])
        loaded = runners._Loaded(model, "torchvision", ["", "a", "b"], lambda _: torch.zeros(3, 5, 5),
                                 5, threading.Lock())
        boxes = runners._torch_detect(loaded, Image.new("RGB", (5, 5)), "cpu", runners.InferOptions(iou=0.4))
        self.assertEqual([box["label"] for box in boxes], ["a", "b"])
        self.assertEqual(model.roi_heads.nms_thresh, 0.4)

    def test_precision_probe_targets_selected_gpu_and_yolo_reports_half(self):
        props = [SimpleNamespace(major=8, total_memory=n) for n in (1, 2)]
        with (
            patch.object(torch.cuda, "device_count", return_value=2),
            patch.object(torch.cuda, "get_device_properties", side_effect=props.__getitem__),
            patch.object(torch.cuda, "get_device_name", return_value="test"),
            patch.object(torch.cuda, "device") as select,
            patch.object(torch.cuda, "is_bf16_supported", return_value=True),
            patch.object(device, "_is_rocm", return_value=False),
        ):
            plan = device._cuda_plan()
            select.assert_called_once_with(1)
            select.return_value.__exit__.assert_called_once()
            self.assertEqual(plan.precision, "bf16")
        with (
            patch.object(inference, "configure", return_value=plan),
            patch.object(inference, "require_model", return_value={"id": "yolov8n", "task": "detect"}),
            patch.object(inference, "predict", return_value=([], [])),
        ):
            result = inference.infer_image("yolov8n", Image.new("RGB", (4, 4)))
            self.assertEqual(result["precision"], "fp16")

    def test_tiny_benchmark_runs_real_models_without_installing(self):
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, NET_DATA=root), redirect_stdout(output):
            benchmark.main(["--tiny", "--device", "cpu", "--runs", "2"])
            self.assertEqual(os.listdir(root), [])
        reports = json.loads(output.getvalue())
        self.assertEqual([row["task"] for row in reports], ["classify", "detect"])
        for row in reports:
            self.assertEqual(row["warm_runs"], 2)
            self.assertGreater(row["cold_ms"], 0)
            self.assertGreaterEqual(row["warm_p95_ms"], row["warm_median_ms"])
