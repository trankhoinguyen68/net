from __future__ import annotations

import io
import os
import sys
import tempfile
import types
import unittest
import zipfile
from contextlib import contextmanager
from pathlib import Path

from fastapi import HTTPException
from PIL import Image

_TMP = tempfile.mkdtemp(prefix="net-api-")
os.environ["NET_DATA"] = _TMP
os.environ["NET_PORT"] = "8787"

from fastapi.testclient import TestClient  # noqa: E402

from net import db  # noqa: E402
from net.app import _bearer, create_app  # noqa: E402
from net.packages import load_packages  # noqa: E402
from net.paths import data_dir  # noqa: E402
from net.util import now_iso  # noqa: E402


def _png(color: tuple[int, int, int] = (200, 10, 10)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(buf, format="PNG")
    return buf.getvalue()


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(create_app(), client=("127.0.0.1", 50000))
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.__exit__(None, None, None)

    def test_health_shape(self) -> None:
        body = self.client.get("/api/health").json()
        self.assertEqual(
            set(body),
            {
                "ok",
                "device",
                "device_name",
                "vram_gb",
                "ram_gb",
                "backend",
                "precision",
                "gpu_index",
                "gpu_count",
                "compute_capability",
                "note",
            },
        )
        self.assertTrue(body["ok"])
        self.assertIn(body["device"], {"cpu", "cuda", "mps"})
        self.assertIn(body["precision"], {"fp32", "fp16", "bf16"})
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
        removed = self.client.delete(
            f"/api/datasets/sample-classify/images/{detail['images'][0]['id']}"
        )
        self.assertEqual(removed.status_code, 409)
        detect_detail = self.client.get("/api/datasets/sample-detect").json()
        removed_box = self.client.delete(
            f"/api/datasets/sample-detect/images/{detect_detail['images'][0]['id']}"
        )
        self.assertEqual(removed_box.status_code, 409)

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

    def test_dataset_export_round_trip(self) -> None:
        for task, manifest in (("detect", "data.yaml"), ("classify", "labels.json")):
            with self.subTest(task=task):
                url = f"/api/datasets/sample-{task}"
                original = self.client.get(url).json()
                archive = self.client.get(f"{url}/export")
                self.assertEqual(archive.status_code, 200)
                self.assertEqual(archive.headers["content-type"], "application/zip")
                with zipfile.ZipFile(io.BytesIO(archive.content)) as zf:
                    self.assertIn(manifest, zf.namelist())
                result = self.client.post(
                    "/api/datasets",
                    data={"name": "Round trip", "task": task},
                    files={"file": ("sample.zip", archive.content, "application/zip")},
                )
                self.assertEqual(result.status_code, 200, result.text)
                restored = self.client.get(f"/api/datasets/{result.json()['id']}").json()
                self.assertTrue(restored["classes"])
                self.assertEqual(restored["classes"], original["classes"])
                self.assertEqual(len(restored["images"]), len(original["images"]))
                self.assertTrue(all(img["labels"] for img in restored["images"]))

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

    def test_path_traversal_cannot_read_outside_data(self) -> None:
        outside = data_dir().resolve().parent / "net-escape-secret.txt"
        outside.write_text("TOP-SECRET-OUTSIDE", encoding="utf-8")
        self.addCleanup(outside.unlink)
        created = self.client.post("/api/datasets", json={"name": "Escape", "task": "classify"}).json()
        uploaded = self.client.post(
            f"/api/datasets/{created['id']}/images",
            files=[("files", ("a.png", _png(), "image/png"))],
        )
        self.assertEqual(uploaded.status_code, 200, uploaded.text)
        image_id = uploaded.json()["images"][0]["id"]
        image = db.get_image(created["id"], image_id)
        assert image is not None
        climbed = data_dir() / "datasets" / created["id"] / ".." / ".." / outside.name
        image["path"] = str(climbed)
        db.save_image(image)
        leaked = self.client.get(f"/api/datasets/{created['id']}/images/{image_id}")
        self.assertNotEqual(leaked.status_code, 200)
        self.assertNotIn(b"TOP-SECRET", leaked.content)
        encoded = self.client.get(f"/api/datasets/{created['id']}/images/..%2F..%2F{outside.name}")
        self.assertNotEqual(encoded.status_code, 200)
        self.assertNotIn(b"TOP-SECRET", encoded.content)
        image["path"] = str(outside)
        db.save_image(image)
        absolute = self.client.get(f"/api/datasets/{created['id']}/images/{image_id}")
        self.assertEqual(absolute.status_code, 404)
        self.assertNotIn(b"TOP-SECRET", absolute.content)
        link = data_dir() / "datasets" / created["id"] / "escape.png"
        link.symlink_to(outside)
        self.addCleanup(lambda: link.unlink(missing_ok=True))
        image["path"] = str(link)
        db.save_image(image)
        followed = self.client.get(f"/api/datasets/{created['id']}/images/{image_id}")
        self.assertNotEqual(followed.status_code, 200)
        self.assertNotIn(b"TOP-SECRET", followed.content)
        removed = self.client.delete(f"/api/datasets/{created['id']}/images/{image_id}")
        self.assertIn(removed.status_code, {204, 404})
        self.assertEqual(outside.read_text(encoding="utf-8"), "TOP-SECRET-OUTSIDE")

        package_id = "pkg-escape"
        db.save_package(
            {
                "id": package_id,
                "model_id": "yolov8n",
                "format": "pt",
                "status": "done",
                "filename": "escape.pt",
                "size_mb": 0.1,
                "error": None,
                "path": str(outside),
                "imgsz": 128,
                "include_labels": False,
                "created_at": now_iso(),
            }
        )
        load_packages()
        packaged = self.client.get(f"/api/packages/{package_id}/download")
        self.assertNotEqual(packaged.status_code, 200)
        self.assertNotIn(b"TOP-SECRET", packaged.content)
        dotted = self.client.get("/api/packages/%2e%2e/download")
        self.assertNotEqual(dotted.status_code, 200)
        self.assertNotIn(b"TOP-SECRET", dotted.content)

        db.save_model(
            {
                "id": "evil-model",
                "name": "Evil",
                "task": "detect",
                "source": "shop",
                "size_mb": 0.1,
                "path": str(outside),
                "device_ready": True,
                "classes": ["x"],
                "imgsz": 64,
                "arch": "yolov8n",
                "created_at": now_iso(),
            }
        )
        self.addCleanup(lambda: db.delete_model("evil-model"))
        token = self.client.get("/api/settings").json()["token"]
        weight = self.client.get(
            "/v1/models/evil-model/download",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertNotEqual(weight.status_code, 200)
        self.assertNotIn(b"TOP-SECRET", weight.content)

    def test_zip_slip_is_rejected(self) -> None:
        outside = data_dir().resolve().parent / "net-zip-slip.txt"
        absolute = Path("/tmp/net-zip-slip-abs.txt")
        for path in (outside, absolute):
            if path.exists():
                path.unlink()
            self.addCleanup(lambda path=path: path.unlink(missing_ok=True))
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("../net-zip-slip.txt", b"ZIPSLIP")
            archive.writestr("/tmp/net-zip-slip-abs.txt", b"ZIPSLIP")
            archive.writestr("..\\..\\net-zip-slip.txt", b"ZIPSLIP")
            archive.writestr("circle/a.png", _png())
        response = self.client.post(
            "/api/datasets",
            data={"name": "Slip", "task": "classify"},
            files={"file": ("slip.zip", buf.getvalue(), "application/zip")},
        )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertTrue(response.json()["detail"])
        self.assertFalse(outside.exists())
        self.assertFalse(absolute.exists())
        self.assertNotIn(b"ZIPSLIP", response.content)

    def test_detect_zip_imports_and_clamps_boxes(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("images/train/a.png", _png())
            archive.writestr("labels/train/a.txt", "0 0.5 0.5 1.5 0.2\n0 nan 0.1 0.2 0.2\n")
        response = self.client.post(
            "/api/datasets",
            data={"name": "YOLO", "task": "detect"},
            files={"file": ("boxes.zip", buf.getvalue(), "application/zip")},
        )
        self.assertEqual(response.status_code, 200, response.text)
        detail = self.client.get(f"/api/datasets/{response.json()['id']}").json()
        self.assertEqual(len(detail["images"]), 1)
        labels = detail["images"][0]["labels"]
        self.assertEqual(len(labels), 1)
        self.assertEqual(labels[0]["class_name"], "class_0")
        self.assertEqual(labels[0]["x"], 0)
        self.assertEqual(labels[0]["y"], 0.4)
        self.assertEqual(labels[0]["w"], 1)
        self.assertEqual(labels[0]["h"], 0.2)
        for value in (labels[0]["x"], labels[0]["y"], labels[0]["w"], labels[0]["h"]):
            self.assertGreaterEqual(value, 0)
            self.assertLessEqual(value, 1)

    def test_nonfinite_detect_labels_rejected(self) -> None:
        created = self.client.post("/api/datasets", json={"name": "NaN", "task": "detect"}).json()
        uploaded = self.client.post(
            f"/api/datasets/{created['id']}/images",
            files=[("files", ("a.png", _png(), "image/png"))],
        )
        image_id = uploaded.json()["images"][0]["id"]
        for body in (
            '{"labels":[{"class_name":"xe","x":NaN,"y":0.1,"w":0.2,"h":0.2}]}',
            '{"labels":[{"class_name":"xe","x":"NaN","y":0.1,"w":0.2,"h":0.2}]}',
        ):
            response = self.client.put(
                f"/api/datasets/{created['id']}/images/{image_id}/labels",
                content=body.encode(),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(response.status_code, 400, response.text)
            self.assertIn("hữu hạn", response.json()["detail"])
        detail = self.client.get(f"/api/datasets/{created['id']}").json()
        self.assertEqual(detail["images"][0]["labels"], [])

    def test_bearer_non_ascii_is_401(self) -> None:
        with self.assertRaises(HTTPException) as caught:
            _bearer("Bearer café")
        self.assertEqual(caught.exception.status_code, 401)
        token = self.client.get("/api/settings").json()["token"]
        _bearer(f"Bearer {token}")

    def test_failed_weight_download_is_not_installed(self) -> None:
        import net.catalog as catalog

        def empty(_folder: Path, item: dict):
            dest = _folder / item["file"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"")
            return dest, ["person"]

        original = catalog._download_detect
        catalog._download_detect = empty
        try:
            response = self.client.post("/api/catalog/yolov8n/download")
            self.assertEqual(response.status_code, 502, response.text)
            self.assertIsNone(db.get_model("yolov8n"))
            installed = {
                item["id"]: item["installed"] for item in self.client.get("/api/catalog").json()["models"]
            }
            self.assertFalse(installed["yolov8n"])
        finally:
            catalog._download_detect = original
            db.delete_model("yolov8n")

        calls = {"n": 0}

        def attempt(path: str) -> str:
            calls["n"] += 1
            Path(path).write_bytes(b"partial")
            raise RuntimeError("network down")

        class YOLO:
            def __init__(self, path: str) -> None:
                self.names = {0: "person"}

        class Settings:
            def update(self, *_args, **_kwargs) -> None:
                return None

        ultra = types.ModuleType("ultralytics")
        ultra.YOLO = YOLO
        ultra.settings = Settings()
        utils = types.ModuleType("ultralytics.utils")
        downloads = types.ModuleType("ultralytics.utils.downloads")
        downloads.attempt_download_asset = attempt
        saved = {
            name: sys.modules.get(name)
            for name in ("ultralytics", "ultralytics.utils", "ultralytics.utils.downloads")
        }
        sys.modules["ultralytics"] = ultra
        sys.modules["ultralytics.utils"] = utils
        sys.modules["ultralytics.utils.downloads"] = downloads
        try:
            first = self.client.post("/api/catalog/yolov8n/download")
            second = self.client.post("/api/catalog/yolov8n/download")
            self.assertEqual(first.status_code, 502, first.text)
            self.assertEqual(second.status_code, 502, second.text)
            self.assertGreaterEqual(calls["n"], 2)
            self.assertIsNone(db.get_model("yolov8n"))
            installed = {
                item["id"]: item["installed"] for item in self.client.get("/api/catalog").json()["models"]
            }
            self.assertFalse(installed["yolov8n"])
            leftover = data_dir() / "library" / "yolov8n" / "yolov8n.pt"
            self.assertFalse(leftover.is_file())
        finally:
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module
            db.delete_model("yolov8n")

    def test_bad_input_is_4xx(self) -> None:
        created = self.client.post("/api/datasets", json={"name": "Loi", "task": "classify"}).json()
        empty = self.client.post(
            f"/api/datasets/{created['id']}/images",
            files=[("files", ("empty.png", b"", "image/png"))],
        )
        self.assertEqual(empty.status_code, 400, empty.text)
        self.assertTrue(empty.json()["detail"])
        missing = self.client.post(
            "/api/datasets/does-not-exist/images",
            files=[("files", ("a.png", _png(), "image/png"))],
        )
        self.assertEqual(missing.status_code, 404, missing.text)
        self.assertTrue(missing.json()["detail"])
        unknown_model = self.client.post(
            "/api/infer",
            files={"file": ("a.png", _png(), "image/png")},
            data={"model_id": "no-such-model"},
        )
        self.assertEqual(unknown_model.status_code, 404, unknown_model.text)
        self.assertTrue(unknown_model.json()["detail"])
        empty_infer = self.client.post(
            "/api/infer",
            files={"file": ("empty.png", b"", "image/png")},
            data={"model_id": "yolov8n"},
        )
        self.assertEqual(empty_infer.status_code, 400, empty_infer.text)
        self.assertTrue(empty_infer.json()["detail"])
        text_infer = self.client.post(
            "/api/infer",
            files={"file": ("note.txt", b"hello", "text/plain")},
            data={"model_id": "yolov8n"},
        )
        self.assertEqual(text_infer.status_code, 400, text_infer.text)
        self.assertTrue(text_infer.json()["detail"])
        unknown_catalog = self.client.post("/api/catalog/does-not-exist/download")
        self.assertEqual(unknown_catalog.status_code, 404, unknown_catalog.text)
        self.assertTrue(unknown_catalog.json()["detail"])
        bad_json = self.client.post(
            "/api/datasets",
            content=b"",
            headers={"Content-Type": "application/json"},
        )
        self.assertGreaterEqual(bad_json.status_code, 400)
        self.assertLess(bad_json.status_code, 500)
        self.assertTrue(bad_json.json()["detail"])

    def test_settings_hides_token_off_loopback(self) -> None:
        local = self.client.get("/api/settings")
        self.assertEqual(local.status_code, 200, local.text)
        body = local.json()
        self.assertTrue(body["token"])
        self.assertEqual(body["port"], 8787)
        self.assertTrue(body["lan_urls"])
        with _client_host(self.client, "::1"):
            v6 = self.client.get("/api/settings")
        self.assertEqual(v6.status_code, 200, v6.text)
        self.assertEqual(v6.json()["token"], body["token"])
        with _client_host(self.client, "203.0.113.8"):
            denied = self.client.get("/api/settings")
            shown = self.client.get(
                "/api/settings",
                headers={"Authorization": f"Bearer {body['token']}"},
            )
        self.assertEqual(denied.status_code, 401, denied.text)
        self.assertEqual(shown.status_code, 200, shown.text)
        remote = shown.json()
        self.assertIsNone(remote["token"])
        self.assertEqual(remote["port"], body["port"])
        self.assertEqual(remote["lan_urls"], body["lan_urls"])

    def test_lan_infer_requires_token(self) -> None:
        from net.weights import _set_head, build_classifier, save_classifier

        model_id = "lan-cls"
        folder = data_dir() / "library" / model_id
        folder.mkdir(parents=True, exist_ok=True)
        net = build_classifier("squeezenet1_1")
        _set_head(net, 2)
        path = folder / "model.pt"
        save_classifier(path, net, "squeezenet1_1", ["do", "xanh"], 224)
        del net
        db.save_model(
            {
                "id": model_id,
                "name": "LAN",
                "task": "classify",
                "source": "trained",
                "size_mb": 1,
                "path": str(path),
                "device_ready": True,
                "classes": ["do", "xanh"],
                "imgsz": 224,
                "arch": "squeezenet1_1",
                "created_at": now_iso(),
            }
        )
        self.addCleanup(lambda: db.delete_model(model_id))

        def post(client_host: str | None, token: str | None):
            headers = {"Authorization": f"Bearer {token}"} if token else None
            kwargs = {
                "files": {"file": ("a.png", _png(), "image/png")},
                "data": {"model_id": model_id},
            }
            if headers:
                kwargs["headers"] = headers
            if client_host is None:
                return self.client.post("/api/infer", **kwargs)
            with _client_host(self.client, client_host):
                return self.client.post("/api/infer", **kwargs)

        local = post(None, None)
        self.assertEqual(local.status_code, 200, local.text)
        self.assertEqual(local.json()["task"], "classify")
        self.assertTrue(local.json()["classes"])
        missing = post("203.0.113.8", None)
        self.assertEqual(missing.status_code, 401, missing.text)
        self.assertTrue(missing.json()["detail"])
        wrong = post("203.0.113.8", "nope")
        self.assertEqual(wrong.status_code, 401, wrong.text)
        token = self.client.get("/api/settings").json()["token"]
        allowed = post("203.0.113.8", token)
        self.assertEqual(allowed.status_code, 200, allowed.text)
        self.assertEqual(allowed.json()["task"], "classify")
        with _client_host(self.client, "203.0.113.8"):
            health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200, health.text)
        self.assertTrue(health.json()["ok"])

    def test_torch_load_refuses_path_outside_data(self) -> None:
        import torch

        from net.catalog import _read_detect_file
        from net.util import NotFound
        from net.weights import load_classifier, load_detector

        outside = data_dir().resolve().parent / "net-outside-weight.pt"
        outside.write_bytes(b"not-a-weight")
        self.addCleanup(lambda: outside.unlink(missing_ok=True))
        calls: list[object] = []
        real_load = torch.load

        def spy(*args, **kwargs):
            calls.append(kwargs.get("weights_only"))
            return real_load(*args, **kwargs)

        torch.load = spy
        try:
            with self.assertRaises(NotFound):
                load_classifier(outside, "cpu")
            with self.assertRaises(NotFound):
                load_detector(outside, "cpu")
            with self.assertRaises(NotFound):
                _read_detect_file(outside)
            self.assertEqual(calls, [])
            inside = data_dir() / "library" / "probe-ultra.pt"
            inside.parent.mkdir(parents=True, exist_ok=True)
            inside.write_bytes(b"\0" * 1_000_000)
            self.addCleanup(lambda: inside.unlink(missing_ok=True))
            with self.assertRaises(Exception) as caught:
                _read_detect_file(inside)
            self.assertNotIsInstance(caught.exception, NotFound)
            self.assertEqual(calls, [False])
            self.assertFalse(inside.is_file())
        finally:
            torch.load = real_load

    def test_box_that_hangs_off_the_image_is_clipped(self) -> None:
        created = self.client.post("/api/datasets", json={"name": "Clip", "task": "detect"}).json()
        uploaded = self.client.post(
            f"/api/datasets/{created['id']}/images",
            files=[("files", ("a.png", _png(), "image/png"))],
        )
        image_id = uploaded.json()["images"][0]["id"]
        clipped = self.client.put(
            f"/api/datasets/{created['id']}/images/{image_id}/labels",
            json={"labels": [{"class_name": "xe", "x": 0.8, "y": 0.7, "w": 0.5, "h": 0.5}]},
        )
        self.assertEqual(clipped.status_code, 200, clipped.text)
        box = clipped.json()["labels"][0]
        self.assertEqual(box["x"], 0.8)
        self.assertEqual(box["y"], 0.7)
        self.assertEqual(box["w"], 0.2)
        self.assertEqual(box["h"], 0.3)
        empty = self.client.put(
            f"/api/datasets/{created['id']}/images/{image_id}/labels",
            json={"labels": [{"class_name": "xe", "x": 1, "y": 0, "w": 0.2, "h": 0.2}]},
        )
        self.assertEqual(empty.status_code, 400, empty.text)
        self.assertIn("diện tích", empty.json()["detail"])

    def test_detect_validation_images_are_held_out(self) -> None:
        from net.datasets import materialize_detect

        created = self.client.post("/api/datasets", json={"name": "Split", "task": "detect"}).json()
        for index in range(5):
            uploaded = self.client.post(
                f"/api/datasets/{created['id']}/images",
                files=[("files", (f"{index}.png", _png(), "image/png"))],
            )
            image_id = uploaded.json()["images"][0]["id"]
            saved = self.client.put(
                f"/api/datasets/{created['id']}/images/{image_id}/labels",
                json={"labels": [{"class_name": "hop", "x": 0.1, "y": 0.1, "w": 0.2, "h": 0.2}]},
            )
            self.assertEqual(saved.status_code, 200, saved.text)
        dest = data_dir() / "split-check"
        materialize_detect(created["id"], dest)
        train = {path.name for path in (dest / "images" / "train").iterdir()}
        val = {path.name for path in (dest / "images" / "val").iterdir()}
        self.assertTrue(train)
        self.assertTrue(val)
        self.assertFalse(train & val)
        self.assertEqual(len(train) + len(val), 5)

    def test_training_refuses_the_wrong_runner(self) -> None:
        from net.training import _require_trainable

        with self.assertRaises(ValueError) as detect_caught:
            _require_trainable({"id": "ssd300_vgg16", "task": "detect", "arch": "ssd300_vgg16"})
        self.assertIn("YOLO", str(detect_caught.exception))
        with self.assertRaises(ValueError) as classify_caught:
            _require_trainable({"id": "yolov8n-cls", "task": "classify", "arch": "yolov8n-cls"})
        self.assertIn("torchvision", str(classify_caught.exception))
        _require_trainable({"id": "trained-x", "task": "detect", "arch": "yolo11x"})
        _require_trainable({"id": "trained-y", "task": "classify", "arch": "resnet50"})

    def test_infer_rejects_nan_and_huge_max_det(self) -> None:
        image = {"file": ("a.png", _png(), "image/png")}
        nan = self.client.post("/api/infer", files=image, data={"model_id": "yolov8n", "conf": "nan"})
        self.assertGreaterEqual(nan.status_code, 400, nan.text)
        self.assertLess(nan.status_code, 500)
        huge = self.client.post(
            "/api/infer",
            files=image,
            data={"model_id": "yolov8n", "max_det": "100000"},
        )
        self.assertEqual(huge.status_code, 400, huge.text)
        self.assertIn("max_det", huge.json()["detail"])

    def test_ui_file_refuses_a_sibling_prefix(self) -> None:
        from net.app import _ui_file

        root = Path(tempfile.mkdtemp(prefix="net-ui-"))
        self.addCleanup(lambda: __import__("shutil").rmtree(root.parent / (root.name + "-evil"), ignore_errors=True))
        self.addCleanup(lambda: __import__("shutil").rmtree(root, ignore_errors=True))
        (root / "index.html").write_text("app", encoding="utf-8")
        (root / "app.js").write_text("js", encoding="utf-8")
        sibling = root.parent / (root.name + "-evil")
        sibling.mkdir()
        (sibling / "secret.txt").write_text("SECRET", encoding="utf-8")
        leaked = _ui_file(root, f"../{sibling.name}/secret.txt")
        self.assertIsNone(leaked)
        self.assertEqual(_ui_file(root, "app.js"), (root / "app.js").resolve())
        self.assertEqual(_ui_file(root, "shop"), (root / "index.html").resolve())
        self.assertEqual(_ui_file(root, "api"), (root / "index.html").resolve())
        self.assertEqual(_ui_file(root, "api/"), (root / "index.html").resolve())
        self.assertIsNone(_ui_file(root, "api/health"))


@contextmanager
def _client_host(client: TestClient, host: str):
    transport = client._transport
    previous = transport.client
    transport.client = (host, previous[1])
    try:
        yield
    finally:
        transport.client = previous


if __name__ == "__main__":
    unittest.main()
