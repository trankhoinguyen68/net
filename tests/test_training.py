import os
import tempfile
import unittest
from unittest.mock import patch

from net import db, runs
from net.catalog import download
from net.datasets import create_empty_dataset, ensure_samples
from net.paths import data_dir
from net.train_api import RunIn, pause, preview, resume, start_run
from net.training import execute_run, get_trainer
from net.util import now_iso
from net.weights import build_classifier, save_classifier


class TrainingTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, NET_DATA=folder))
        self.enterContext(patch.object(db, "_conn", None))
        self.enterContext(patch.object(runs, "_runs", {}))
        self.enterContext(patch("net.train_api.device_info", return_value={"device": "cpu", "device_name": "CPU"}))
        self.submit = self.enterContext(patch.object(get_trainer(), "submit"))
        db.init_db()
        self.addCleanup(db._conn.close)
        ensure_samples()

    def test_invalid_data_and_parameters_never_queue(self):
        download("mcu-cls-pico")
        empty = create_empty_dataset("Empty", "classify")
        args = dict(model_id="mcu-cls-pico", dataset_id="sample-classify", preset="custom")
        for invalid in ({"dataset_id": empty["id"]}, {"dataset_id": "sample-detect"},
                        {"lr": float("nan")}, {"batch": 0}, {"epochs": -1}):
            with self.assertRaises(ValueError):
                start_run(RunIn(**(args | invalid)))
        self.assertEqual(db.list_runs(), [])
        self.submit.assert_not_called()

    def test_http_worker_pause_and_resume(self):
        from fastapi.testclient import TestClient
        from net.app import create_app
        from net.training import Trainer

        download("mcu-det-pico")
        worker = Trainer()
        self.submit.side_effect = worker.submit
        with TestClient(create_app(), client=("127.0.0.1", 50000)) as client:
            body = dict(model_id="mcu-det-pico", dataset_id="sample-detect", preset="standard")
            plan = client.post("/api/runs/preview", json=body).json()
            self.assertEqual(plan["imgsz"], 96)
            run = client.post("/api/runs", json=body).json()
            url = f"/api/runs/{run['id']}"
            self.assertEqual(client.post(f"{url}/pause").status_code, 200)
            client.get(f"{url}/events")
            self.assertEqual(client.get(url).json()["status"], "paused")
            self.assertEqual(client.post(f"{url}/resume").status_code, 200)
            client.get(f"{url}/events")
            done = client.get(url).json()
            self.assertEqual(done["status"], "done", done["log"])
            self.assertEqual(len(done["metrics"]), plan["total_steps"])

    def test_native_cpu_pause_reload_resume(self):
        arch = "squeezenet1_1"
        path = data_dir() / "library" / arch / "model.pt"
        classes = [str(i) for i in range(1000)]
        save_classifier(path, build_classifier(arch), arch, classes, 224)
        db.save_model(dict(id=arch, arch=arch, name=arch, source="shop", task="classify",
                           size_mb=5, path=str(path), device_ready=True, classes=classes,
                           imgsz=224, created_at=now_iso()))
        for model, task, size in ((arch, "classify", 128), ("mcu-cls-pico", "classify", 96),
                                  ("mcu-det-nano", "detect", 160)):
            with self.subTest(model=model):
                if model != arch:
                    download(model)
                body = RunIn(model_id=model, dataset_id=f"sample-{task}", preset="fast")
                plan = preview(body)
                queued = start_run(body)
                self.assertEqual(plan["imgsz"], size)
                self.assertEqual(queued["imgsz"], size)
                rid = queued["id"]
                self.submit.assert_called_with(rid)
                pause(rid)
                execute_run(rid)
                runs.load_runs()
                runs.recover_interrupted()
                paused = runs.get_run(rid)
                self.assertEqual(paused["status"], "paused", paused["log"])
                self.assertEqual(len(paused["metrics"]), 1)
                self.assertIsNone(db.get_model(f"trained-{rid}"))
                resume(rid)
                with self.assertRaises(ValueError):
                    resume(rid)
                execute_run(rid)
                done = db.get_run(rid)
                self.assertEqual(done["status"], "done", done["log"])
                self.assertEqual([m["step"] for m in done["metrics"]], list(range(1, plan["total_steps"] + 1)))
                self.assertEqual("accuracy" in done["metrics"][-1], task == "classify")
                self.assertEqual(db.get_model(f"trained-{rid}")["imgsz"], size)
                self.assertFalse(runs.checkpoint_path(rid).exists())
