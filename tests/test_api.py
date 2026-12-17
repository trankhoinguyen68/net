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


if __name__ == "__main__":
    unittest.main()
