import io
import os
import tempfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp())

from app import geometry, main  # noqa: E402
from app.sam import SamService  # noqa: E402


class FakeBackend:
    """Stands in for SAM: 'segments' a disc around the first positive click."""

    def __init__(self):
        self.embeds = 0
        self.decodes = 0

    def embed(self, image):
        self.embeds += 1
        return {"size": image.size}

    def decode(self, state, points, labels, box=None):
        self.decodes += 1
        w, h = state["size"]
        yy, xx = np.mgrid[0:h, 0:w]
        x, y = next((p for p, l in zip(points, labels) if l == 1), points[0]) if points else (w / 2, h / 2)
        mask = (xx - x) ** 2 + (yy - y) ** 2 <= 30 ** 2
        for (nx, ny), l in zip(points, labels):  # negative clicks carve a hole
            if l == 0:
                mask &= (xx - nx) ** 2 + (yy - ny) ** 2 > 10 ** 2
        return mask, 0.9


def test_mask_to_polygon_rectangle():
    m = np.zeros((100, 200), bool)
    m[20:60, 50:150] = True
    poly, bbox = geometry.mask_to_polygon(m)
    assert bbox == [50.0, 20.0, 100.0, 40.0]
    assert 4 <= len(poly) <= 8  # simplified, not hundreds of points
    back = geometry.polygon_to_mask(poly, 100, 200)
    assert geometry.mask_iou(m, back) > 0.97


def test_mask_to_polygon_empty_and_tiny():
    assert geometry.mask_to_polygon(np.zeros((50, 50), bool)) is None
    tiny = np.zeros((50, 50), bool)
    tiny[5:7, 5:7] = True
    assert geometry.mask_to_polygon(tiny) is None


@pytest.fixture()
def client():
    fake = FakeBackend()
    main.sam_service = SamService(backend=fake)
    with TestClient(main.app) as c:
        c.fake = fake
        yield c


@pytest.fixture()
def image_id(client):
    buf = io.BytesIO()
    Image.new("RGB", (300, 200), (90, 90, 90)).save(buf, "JPEG")
    pid = client.post("/api/projects", json={"name": "sam-" + os.urandom(3).hex()}).json()["id"]
    r = client.post(f"/api/projects/{pid}/images", files=[("files", ("s.jpg", buf.getvalue(), "image/jpeg"))])
    return r.json()[0]["id"]


def test_predict_returns_polygon_and_bbox(client, image_id):
    r = client.post("/api/sam/predict", json={"image_id": image_id, "points": [[100, 100]], "labels": [1]})
    assert r.status_code == 200
    d = r.json()
    assert d["polygon"] and len(d["polygon"]) >= 3
    x, y, w, h = d["bbox"]
    assert abs(x - 70) <= 2 and abs(y - 70) <= 2 and abs(w - 60) <= 3 and abs(h - 60) <= 3
    assert d["score"] == 0.9


def test_embedding_is_cached_across_clicks(client, image_id):
    for pts, lab in [([[100, 100]], [1]), ([[100, 100], [100, 100]], [1, 0]), ([[110, 100]], [1])]:
        assert client.post("/api/sam/predict", json={"image_id": image_id, "points": pts, "labels": lab}).status_code == 200
    assert client.fake.embeds == 1 and client.fake.decodes == 3
    r = client.post("/api/sam/embed", json={"image_id": image_id})
    assert r.json()["cached"] is True


def test_validation_and_404(client, image_id):
    assert client.post("/api/sam/predict", json={"image_id": image_id, "points": [], "labels": []}).status_code == 400
    assert client.post("/api/sam/predict", json={"image_id": image_id, "points": [[1, 1]], "labels": []}).status_code == 400
    assert client.post("/api/sam/predict", json={"image_id": 99999, "points": [[1, 1]], "labels": [1]}).status_code == 404


def test_status_and_unavailable_without_torch(image_id):
    main.sam_service = SamService()  # real service, no torch installed in this test env
    with TestClient(main.app) as c:
        s = c.get("/api/sam/status").json()
        assert "available" in s and s["loaded"] is False
        if not SamService.deps_installed():
            assert s["available"] is False
            r = c.post("/api/sam/predict", json={"image_id": image_id, "points": [[1, 1]], "labels": [1]})
            assert r.status_code == 503


def test_box_only_prompt(client, image_id):
    r = client.post("/api/sam/predict", json={"image_id": image_id, "points": [], "labels": [], "box": [50, 50, 200, 150]})
    assert r.status_code == 200 and r.json()["polygon"]
