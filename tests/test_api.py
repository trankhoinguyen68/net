from __future__ import annotations

import io
import os
import tempfile
import unittest
import zipfile

from PIL import Image

_TMP = tempfile.mkdtemp(prefix="net-api-")
os.environ["NET_DATA"] = _TMP
os.environ["NET_PORT"] = "8787"

from fastapi.testclient import TestClient  # noqa: E402

from net.app import create_app  # noqa: E402
from net.export import build_dataset_zip  # noqa: E402
from net.util import NotFound  # noqa: E402


def _png(color: tuple[int, int, int] = (200, 10, 10)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(buf, format="PNG")
    return buf.getvalue()


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(create_app())
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.__exit__(None, None, None)

    def test_health_shape(self) -> None:
        body = self.client.get("/api/health").json()
        self.assertEqual(set(body), {"ok", "device", "device_name", "vram_gb", "ram_gb"})
        self.assertTrue(body["ok"])
        self.assertIn(body["device"], {"cpu", "cuda", "mps"})
        self.assertGreater(body["ram_gb"], 0)
        if body["device"] != "cuda":
            self.assertIsNone(body["vram_gb"])

    def test_catalog_ids(self) -> None:
        from net.catalog import CATALOG

        body = self.client.get("/api/catalog").json()
        ids = [item["id"] for item in body["models"]]
        self.assertEqual(ids, [item["id"] for item in CATALOG])
        self.assertEqual(len(ids), len(set(ids)))
        by_id = {item["id"]: item for item in body["models"]}
        detect = by_id["yolov8n"]
        classify = by_id["mobilenet_v3_small"]
        self.assertEqual(detect["name"], "YOLOv8n")
        self.assertEqual(detect["task"], "detect")
        self.assertEqual(detect["family"], "yolov8")
        self.assertEqual(detect["size"], "n")
        self.assertIsInstance(detect["params"], str)
        self.assertFalse(detect["installed"])
        self.assertEqual(classify["name"], "MobileNetV3-Small")
        self.assertEqual(classify["task"], "classify")
        self.assertIsNone(classify["size"])
        self.assertEqual(classify["family"], "mobilenet")
        self.assertEqual(by_id["yolov9t"]["size"], "n")
        self.assertEqual(by_id["yolov9c"]["size"], "l")
        self.assertEqual(by_id["yolov9e"]["size"], "x")
        self.assertEqual(by_id["yolov10b"]["size"], "m")
        self.assertEqual(by_id["yolov8n-cls"]["task"], "classify")
        self.assertEqual(by_id["yolov8n-cls"]["size"], "n")
        self.assertEqual(by_id["yolov8n-cls"]["family"], "yolov8")
        self.assertIsNone(by_id["swin_t"]["size"])
        self.assertEqual(by_id["swin_t"]["family"], "swin")
        self.assertEqual(by_id["ssdlite320_mobilenet_v3_large"]["task"], "detect")
        self.assertIsNone(by_id["ssdlite320_mobilenet_v3_large"]["size"])
        self.assertEqual(by_id["rtdetr-x"]["family"], "rtdetr")
        self.assertIn("yolo26n", by_id)
        self.assertIn("yolo12x", by_id)
        self.assertFalse(any(marker in model_id for model_id in ids for marker in ("-seg", "-pose", "-obb")))

    def test_infer_missing_weight(self) -> None:
        missing = self.client.post(
            "/api/infer",
            files={"file": ("a.png", _png(), "image/png")},
            data={"model_id": "yolov8x"},
        )
        self.assertEqual(missing.status_code, 409)
        unknown = self.client.post(
            "/api/infer",
            files={"file": ("a.png", _png(), "image/png")},
            data={"model_id": "not-a-model"},
        )
        self.assertEqual(unknown.status_code, 404)

    def test_projects(self) -> None:
        created = self.client.post("/api/projects", json={"name": "Thu nghiem"}).json()
        self.assertEqual(created["name"], "Thu nghiem")
        self.assertEqual(created["notes"], "")
        self.assertTrue(created["id"])
        listed = self.client.get("/api/projects").json()["projects"]
        self.assertTrue(any(item["id"] == created["id"] for item in listed))

    def test_builtin_samples_are_read_only(self) -> None:
        body = self.client.get("/api/datasets").json()
        datasets = {item["id"]: item for item in body["datasets"]}
        self.assertIn("sample-classify", datasets)
        self.assertIn("sample-detect", datasets)
        classify = datasets["sample-classify"]
        self.assertIsInstance(classify["images"], int)
        self.assertGreater(classify["images"], 0)
        self.assertIsInstance(classify["classes"], int)
        self.assertGreater(classify["classes"], 0)
        self.assertTrue(classify["sample"])
        self.assertEqual(datasets["sample-detect"]["task"], "detect")
        detail = self.client.get("/api/datasets/sample-classify").json()
        self.assertIsInstance(detail["classes"], list)
        self.assertGreater(len(detail["images"]), 0)
        self.assertTrue(detail["images"][0]["url"].startswith("/api/datasets/sample-classify/images/"))
        image = self.client.get(detail["images"][0]["url"])
        self.assertEqual(image.status_code, 200)
        self.assertTrue(image.headers["content-type"].startswith("image/"))
        forbidden = self.client.post(
            "/api/datasets/sample-classify/images",
            files=[("files", ("a.png", _png(), "image/png"))],
        )
        self.assertEqual(forbidden.status_code, 409)
        labeled = self.client.put(
            f"/api/datasets/sample-classify/images/{detail['images'][0]['id']}/labels",
            json={"labels": [{"class_name": "nope"}]},
        )
        self.assertEqual(labeled.status_code, 409)

    def test_hand_label_classify_and_detect(self) -> None:
        created = self.client.post("/api/datasets", json={"name": "Tay", "task": "classify"}).json()
        self.assertEqual(created["images"], 0)
        self.assertEqual(created["classes"], 0)
        self.assertFalse(created["sample"])
        uploaded = self.client.post(
            f"/api/datasets/{created['id']}/images",
            files=[("files", ("mot.png", _png(), "image/png"))],
        )
        self.assertEqual(uploaded.status_code, 200, uploaded.text)
        image_id = uploaded.json()["images"][0]["id"]
        saved = self.client.put(
            f"/api/datasets/{created['id']}/images/{image_id}/labels",
            json={"labels": [{"class_name": "do"}]},
        ).json()
        self.assertEqual(saved["labels"], [{"class_name": "do"}])
        detail = self.client.get(f"/api/datasets/{created['id']}").json()
        self.assertEqual(detail["classes"], ["do"])
        self.assertEqual(detail["images"][0]["labels"], [{"class_name": "do"}])
        listed = {item["id"]: item for item in self.client.get("/api/datasets").json()["datasets"]}
        self.assertEqual(listed[created["id"]]["images"], 1)
        self.assertEqual(listed[created["id"]]["classes"], 1)
        rejected = self.client.post(
            f"/api/datasets/{created['id']}/images",
            files=[("files", ("note.txt", b"hello", "text/plain"))],
        )
        self.assertEqual(rejected.status_code, 400)

        detect = self.client.post("/api/datasets", json={"name": "Hop", "task": "detect"}).json()
        up = self.client.post(
            f"/api/datasets/{detect['id']}/images",
            files=[("files", ("anh.png", _png((10, 10, 10)), "image/png"))],
        ).json()
        image_id = up["images"][0]["id"]
        boxed = self.client.put(
            f"/api/datasets/{detect['id']}/images/{image_id}/labels",
            json={"labels": [{"class_name": "xe", "x": -0.2, "y": 0.1, "w": 2, "h": 0.3}]},
        ).json()
        self.assertEqual(boxed["labels"][0]["x"], 0)
        self.assertEqual(boxed["labels"][0]["w"], 1)
        self.assertEqual(boxed["labels"][0]["class_name"], "xe")
        gone = self.client.delete(f"/api/datasets/{detect['id']}/images/{image_id}")
        self.assertEqual(gone.status_code, 204)
        self.assertEqual(self.client.get(f"/api/datasets/{detect['id']}").json()["images"], [])

    def test_zip_classify(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("circle/a.png", _png((255, 0, 0)))
            archive.writestr("square/b.png", _png((0, 0, 255)))
        response = self.client.post(
            "/api/datasets",
            data={"name": "Zip lop", "task": "classify"},
            files={"file": ("lop.zip", buf.getvalue(), "application/zip")},
        )
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["images"], 2)
        self.assertEqual(body["classes"], 2)
        self.assertFalse(body["sample"])

    def test_lan_requires_token(self) -> None:
        missing = self.client.get("/v1/models")
        self.assertEqual(missing.status_code, 401)
        settings = self.client.get("/api/settings").json()
        self.assertTrue(settings["token"])
        self.assertEqual(settings["port"], 8787)
        self.assertTrue(any("localhost" in url for url in settings["lan_urls"]))
        allowed = self.client.get("/v1/models", headers={"Authorization": f"Bearer {settings['token']}"})
        self.assertEqual(allowed.status_code, 200)
        self.assertEqual(allowed.json(), {"data": []})
        denied = self.client.get("/v1/packages/missing/download", headers={"Authorization": "Bearer nope"})
        self.assertEqual(denied.status_code, 401)

    def test_missing_run_and_package(self) -> None:
        self.assertEqual(self.client.get("/api/runs/missing").status_code, 404)
        self.assertEqual(
            self.client.post(
                "/api/runs",
                json={"model_id": "mobilenet_v3_small", "dataset_id": "sample-classify", "preset": "fast"},
            ).status_code,
            409,
        )
        self.assertEqual(
            self.client.post(
                "/api/packages",
                json={"model_id": "yolov8n", "format": "net", "imgsz": 128, "include_labels": True},
            ).status_code,
            409,
        )
        self.assertEqual(
            self.client.post(
                "/api/runs",
                json={"model_id": "not-a-model", "dataset_id": "sample-classify", "preset": "fast"},
            ).status_code,
            404,
        )

    def test_export_hand_labeled_and_samples(self) -> None:
        created = self.client.post("/api/datasets", json={"name": "Tay", "task": "classify"}).json()
        uploaded = self.client.post(
            f"/api/datasets/{created['id']}/images",
            files=[("files", ("mot.png", _png(), "image/png"))],
        )
        self.assertEqual(uploaded.status_code, 200, uploaded.text)
        image_id = uploaded.json()["images"][0]["id"]
        labeled = self.client.put(
            f"/api/datasets/{created['id']}/images/{image_id}/labels",
            json={"labels": [{"class_name": "do"}]},
        )
        self.assertEqual(labeled.status_code, 200, labeled.text)
        exported = self.client.get(f"/api/datasets/{created['id']}/export")
        self.assertEqual(exported.status_code, 200, exported.text)
        self.assertIn("application/zip", exported.headers["content-type"])
        self.assertIn("attachment", exported.headers["content-disposition"])
        self.assertIn(f'{created["id"]}.zip', exported.headers["content-disposition"])
        with zipfile.ZipFile(io.BytesIO(exported.content)) as archive:
            names = archive.namelist()
            self.assertIn("labels.json", names)
            self.assertIn("do/mot.png", names)
            self.assertEqual(archive.read("do/mot.png"), _png())
            manifest = json_loads(archive.read("labels.json"))
            self.assertEqual(manifest["task"], "classify")
            self.assertEqual(manifest["classes"], ["do"])
            self.assertEqual(manifest["images"][0]["file"], "do/mot.png")
            self.assertEqual(manifest["images"][0]["class_name"], "do")
            for name in names:
                self.assertFalse(name.startswith("/"))
                self.assertNotIn("..", name.split("/"))

        detect = self.client.post("/api/datasets", json={"name": "Hop tay", "task": "detect"}).json()
        up = self.client.post(
            f"/api/datasets/{detect['id']}/images",
            files=[("files", ("anh.png", _png((10, 10, 10)), "image/png"))],
        )
        self.assertEqual(up.status_code, 200, up.text)
        image_id = up.json()["images"][0]["id"]
        boxed = self.client.put(
            f"/api/datasets/{detect['id']}/images/{image_id}/labels",
            json={"labels": [{"class_name": "xe", "x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}]},
        )
        self.assertEqual(boxed.status_code, 200, boxed.text)
        exported = self.client.get(f"/api/datasets/{detect['id']}/export")
        self.assertEqual(exported.status_code, 200, exported.text)
        with zipfile.ZipFile(io.BytesIO(exported.content)) as archive:
            names = archive.namelist()
            self.assertEqual(sorted(names), ["data.yaml", "images/anh.png", "labels/anh.txt"])
            self.assertEqual(archive.read("images/anh.png"), _png((10, 10, 10)))
            self.assertEqual(
                archive.read("labels/anh.txt").decode(),
                "0 0.250000 0.400000 0.300000 0.400000\n",
            )
            spec = archive.read("data.yaml").decode()
            self.assertIn("nc: 1", spec)
            self.assertIn("0: 'xe'", spec)

        classify_sample = self.client.get("/api/datasets/sample-classify/export")
        self.assertEqual(classify_sample.status_code, 200, classify_sample.text)
        with zipfile.ZipFile(io.BytesIO(classify_sample.content)) as archive:
            names = archive.namelist()
            self.assertIn("labels.json", names)
            self.assertTrue(any(name.startswith("circle/") and name.endswith(".png") for name in names))
            self.assertTrue(any(name.startswith("square/") and name.endswith(".png") for name in names))
            manifest = json_loads(archive.read("labels.json"))
            self.assertEqual(set(manifest["classes"]), {"circle", "square"})
            self.assertGreaterEqual(len(manifest["images"]), 8)

        detect_sample = self.client.get("/api/datasets/sample-detect/export")
        self.assertEqual(detect_sample.status_code, 200, detect_sample.text)
        with zipfile.ZipFile(io.BytesIO(detect_sample.content)) as archive:
            names = archive.namelist()
            self.assertIn("data.yaml", names)
            self.assertTrue(any(name.startswith("images/") and name.endswith(".png") for name in names))
            self.assertTrue(any(name.startswith("labels/") and name.endswith(".txt") for name in names))
            spec = archive.read("data.yaml").decode()
            self.assertIn("hop", spec)
            label = archive.read("labels/hop-0.txt").decode().split()
            self.assertEqual(len(label), 5)
            self.assertEqual(label[0], "0")

    def test_export_unknown_and_path_escape(self) -> None:
        from pathlib import Path

        missing = self.client.get("/api/datasets/does-not-exist/export")
        self.assertEqual(missing.status_code, 404)

        secret = Path("/tmp/net-export-secret.txt")
        secret.write_text("TOP-SECRET-EXPORT", encoding="utf-8")
        self.addCleanup(lambda: secret.unlink(missing_ok=True))
        outside = Path("/tmp/net-export-outside")
        outside.mkdir(exist_ok=True)
        marker = outside / "marker.txt"
        marker.write_text("TOP-SECRET-EXPORT", encoding="utf-8")
        self.addCleanup(lambda: marker.unlink(missing_ok=True))

        escapes = [
            "..",
            "../..",
            "../../..",
            "/tmp/net-export-outside",
            "sample-classify/../../../tmp/net-export-outside",
            "..\\..\\tmp\\net-export-outside",
            "a/../../tmp/net-export-outside",
            "",
            ".",
        ]
        for dataset_id in escapes:
            with self.assertRaises(NotFound):
                build_dataset_zip(dataset_id)
            status, body = _raw_get(self.client.app, f"/api/datasets/{dataset_id}/export")
            self.assertEqual(status, 404, dataset_id)
            self.assertNotIn(b"TOP-SECRET-EXPORT", body)

        smuggled = self.client.get("/api/datasets/..%2f..%2f..%2ftmp/net-export-outside/export")
        self.assertEqual(smuggled.status_code, 404)
        self.assertNotIn(b"TOP-SECRET-EXPORT", smuggled.content)

        created = self.client.post("/api/datasets", json={"name": "Lo", "task": "classify"}).json()
        uploaded = self.client.post(
            f"/api/datasets/{created['id']}/images",
            files=[("files", ("mot.png", _png(), "image/png"))],
        )
        image_id = uploaded.json()["images"][0]["id"]
        self.client.put(
            f"/api/datasets/{created['id']}/images/{image_id}/labels",
            json={"labels": [{"class_name": "do"}]},
        )
        from net import db

        image = db.get_image(created["id"], image_id)
        assert image is not None
        image["path"] = str(secret)
        db.save_image(image)
        exported = self.client.get(f"/api/datasets/{created['id']}/export")
        self.assertEqual(exported.status_code, 200, exported.text)
        self.assertNotIn(b"TOP-SECRET-EXPORT", exported.content)
        with zipfile.ZipFile(io.BytesIO(exported.content)) as archive:
            self.assertNotIn("do/mot.png", archive.namelist())

    def test_infer_conf_cutoff_on_real_scores(self) -> None:
        from pathlib import Path

        from net import db

        model_id = _install_flat_classifier()
        row = db.get_model(model_id)
        assert row is not None
        weight = Path(row["path"])
        self.addCleanup(lambda: weight.unlink(missing_ok=True))
        low = _post_infer(self.client, model_id, conf="0.01")
        high = _post_infer(self.client, model_id, conf="0.99")
        self.assertEqual(low.status_code, 200, low.text)
        self.assertEqual(high.status_code, 200, high.text)
        low_classes = low.json()["classes"]
        high_classes = high.json()["classes"]
        self.assertGreater(len(low_classes), 0)
        self.assertTrue(all("conf" in item and item["conf"] > 0 for item in low_classes))
        self.assertTrue(all(item["conf"] >= 0.01 for item in low_classes))
        self.assertTrue(all(item["conf"] < 0.99 for item in low_classes))
        self.assertLess(len(high_classes), len(low_classes))
        self.assertTrue(all(item["conf"] >= 0.99 for item in high_classes))
        untouched = _post_infer(self.client, model_id)
        default_conf = _post_infer(self.client, model_id, conf="0.25")
        self.assertEqual(untouched.status_code, 200, untouched.text)
        self.assertEqual(default_conf.status_code, 200, default_conf.text)
        self.assertEqual(
            [item["label"] for item in untouched.json()["classes"]],
            [item["label"] for item in default_conf.json()["classes"]],
        )
        self.assertEqual(len(untouched.json()["classes"]), len(low_classes))

        token = self.client.get("/api/settings").json()["token"]
        v1_low = _post_infer(self.client, model_id, conf="0.01", path="/v1/infer", token=token)
        v1_high = _post_infer(self.client, model_id, conf="0.99", path="/v1/infer", token=token)
        self.assertEqual(v1_low.status_code, 200, v1_low.text)
        self.assertEqual(v1_high.status_code, 200, v1_high.text)
        self.assertLess(len(v1_high.json()["classes"]), len(v1_low.json()["classes"]))

    def test_infer_thresholds_reject_out_of_range(self) -> None:
        invalid = [
            {"conf": "1.01"},
            {"conf": "-0.01"},
            {"iou": "1.5"},
            {"iou": "-0.01"},
            {"max_det": "0"},
            {"max_det": "-1"},
        ]
        for fields in invalid:
            response = _post_infer(self.client, "missing-model", **fields)
            self.assertEqual(response.status_code, 400, fields)
        token = self.client.get("/api/settings").json()["token"]
        denied = _post_infer(self.client, "missing-model", conf="2", path="/v1/infer", token=token)
        self.assertEqual(denied.status_code, 400, denied.text)
        for fields in ({"conf": "0"}, {"conf": "1"}, {"iou": "0"}, {"iou": "1"}, {"max_det": "1"}):
            response = _post_infer(self.client, "missing-model", **fields)
            self.assertEqual(response.status_code, 404, fields)

    def test_detect_thresholds_reach_the_model(self) -> None:
        import torch
        from unittest.mock import MagicMock, patch

        from net import db
        from net.paths import data_dir
        from net.util import now_iso

        folder = data_dir() / "library" / "fake-yolo"
        folder.mkdir(parents=True, exist_ok=True)
        weight = folder / "model.pt"
        weight.write_bytes(b"not-a-real-weight")
        self.addCleanup(lambda: weight.unlink(missing_ok=True))
        db.save_model(
            {
                "id": "fake-yolo",
                "name": "Fake",
                "task": "detect",
                "source": "test",
                "size_mb": 0.01,
                "path": str(weight),
                "device_ready": True,
                "classes": ["a"],
                "imgsz": 64,
                "arch": "yolov8n",
                "created_at": now_iso(),
            }
        )
        box = MagicMock()
        box.xyxy = torch.tensor([[0.0, 0.0, 4.0, 4.0]])
        box.cls = torch.tensor([0.0])
        box.conf = torch.tensor([0.8])
        result = MagicMock()
        result.orig_shape = (8, 8)
        result.names = {0: "a"}
        result.boxes = [box]
        yolo = MagicMock()
        yolo.predict.return_value = [result]
        with patch("ultralytics.YOLO", return_value=yolo):
            response = _post_infer(self.client, "fake-yolo", conf="0.4", iou="0.2", max_det="7")
        self.assertEqual(response.status_code, 200, response.text)
        kwargs = yolo.predict.call_args.kwargs
        self.assertEqual(kwargs["conf"], 0.4)
        self.assertEqual(kwargs["iou"], 0.2)
        self.assertEqual(kwargs["max_det"], 7)
        self.assertEqual(response.json()["detections"][0]["label"], "a")

        yolo.predict.reset_mock()
        again = _post_infer(self.client, "fake-yolo")
        self.assertEqual(again.status_code, 200, again.text)
        kwargs = yolo.predict.call_args.kwargs
        self.assertEqual(kwargs["conf"], 0.25)
        self.assertEqual(kwargs["iou"], 0.7)
        self.assertEqual(kwargs["max_det"], 300)


def json_loads(payload: bytes) -> dict:
    import json

    return json.loads(payload)


def _post_infer(client: TestClient, model_id: str, path: str = "/api/infer", token: str | None = None, **fields: str):
    data = {"model_id": model_id, **fields}
    headers = {"Authorization": f"Bearer {token}"} if token else None
    return client.post(path, data=data, files={"file": ("a.png", _png(), "image/png")}, headers=headers)


def _install_flat_classifier() -> str:
    from pathlib import Path

    import torch.nn as nn
    from torchvision.models import mobilenet_v3_small

    from net import db
    from net.paths import data_dir
    from net.util import now_iso
    from net.weights import save_mobilenet

    model_id = "flat-classify"
    existing = db.get_model(model_id)
    if existing and Path(existing["path"]).is_file():
        return model_id
    model = mobilenet_v3_small(weights=None)
    last = model.classifier[-1]
    model.classifier[-1] = nn.Linear(last.in_features, 4)
    nn.init.zeros_(model.classifier[-1].weight)
    nn.init.zeros_(model.classifier[-1].bias)
    path = data_dir() / "library" / model_id / "model.pt"
    save_mobilenet(path, model, ["a", "b", "c", "d"], 224)
    db.save_model(
        {
            "id": model_id,
            "name": "Flat",
            "task": "classify",
            "source": "test",
            "size_mb": 1,
            "path": str(path),
            "device_ready": True,
            "classes": ["a", "b", "c", "d"],
            "imgsz": 224,
            "arch": "mobilenet_v3_small",
            "created_at": now_iso(),
        }
    )
    return model_id


def _raw_get(app, path: str) -> tuple[int, bytes]:
    import asyncio

    status: dict = {}

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        if message["type"] == "http.response.start":
            status["code"] = message["status"]
        elif message["type"] == "http.response.body":
            status["body"] = status.get("body", b"") + message.get("body", b"")

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [],
        "client": ("127.0.0.1", 123),
        "server": ("test", 80),
    }

    async def call():
        await app(scope, receive, send)

    asyncio.run(call())
    return int(status["code"]), status.get("body", b"")


if __name__ == "__main__":
    unittest.main()
