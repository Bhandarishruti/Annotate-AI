import io
import os
import tempfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp())

from app import geometry, main  # noqa: E402
from app.detector import DetectorService, prompt_for  # noqa: E402


class FakeOwl:
    """Raw detections: two overlapping 'person' boxes (NMS must merge), one 'car', one weak 'tram'."""

    def __init__(self):
        self.calls = 0

    def detect(self, image, queries, names=None):
        self.calls += 1
        assert queries[0] == "a pedestrian"  # the label's own prompt is used
        boxes = np.array([[10, 10, 50, 100], [12, 12, 50, 100], [200, 50, 80, 40], [300, 20, 60, 60], [5, 5, 2, 2]], float)
        scores = np.array([0.9, 0.7, 0.6, 0.12, 0.8])
        labels = np.array([0, 0, 4, 5, 0])  # indices into the class-ordered query list
        return {"boxes": boxes, "scores": scores, "labels": labels}


def test_nms_keeps_best_of_overlapping():
    boxes = [[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 10, 10]]
    assert geometry.nms(boxes, [0.5, 0.9, 0.4], 0.5) == [1, 2]


def test_prompt_for():
    assert prompt_for("some_new_class") == "some new class"  # no label list in the code: name in plain words
    assert prompt_for("red-blood_cell") == "red blood cell"
    assert prompt_for({"name": "person", "prompt": " a pedestrian "}) == "a pedestrian"
    assert prompt_for({"name": "person", "prompt": None}) == "person"


@pytest.fixture()
def client():
    fake = FakeOwl()
    main.detector_service = DetectorService(backend=fake)
    with TestClient(main.app) as c:
        c.fake = fake
        yield c


LABELS = [("person", "a pedestrian"), ("bicycle", None), ("cargo_bike", None), ("e_scooter", None),
          ("car", None), ("tram", None)]  # query order = label order (indices used by FakeOwl)


@pytest.fixture()
def image_id(client):
    pid = client.post("/api/projects", json={"name": f"det-{os.urandom(4).hex()}"}).json()["id"]
    for n, p in LABELS:
        client.post(f"/api/projects/{pid}/classes", json={"name": n, "prompt": p})
    buf = io.BytesIO()
    Image.new("RGB", (400, 300), (90, 90, 90)).save(buf, "JPEG")
    return client.post(f"/api/projects/{pid}/images", files=[("files", ("d.jpg", buf.getvalue(), "image/jpeg"))]).json()[0]["id"]


def _classes(client, image_id):
    pid = [p for p in client.get("/api/projects").json() if p["n_images"]][-1]["id"]
    return {c["name"]: c["id"] for c in client.get(f"/api/projects/{pid}/classes").json()}


def test_detect_filters_nms_and_maps_classes(client, image_id):
    classes = _classes(client, image_id)
    r = client.post("/api/detect", json={"image_id": image_id, "threshold": 0.3})
    assert r.status_code == 200
    d = r.json()["detections"]
    assert [x["class_id"] for x in d] == [classes["person"], classes["car"]]  # tram (0.12) < thr, tiny box dropped, NMS merged persons
    assert d[0]["score"] == 0.9 and d[0]["bbox"][:2] == [10.0, 10.0]


def test_threshold_change_uses_cache(client, image_id):
    client.post("/api/detect", json={"image_id": image_id, "threshold": 0.3})
    r = client.post("/api/detect", json={"image_id": image_id, "threshold": 0.1}).json()
    assert client.fake.calls == 1 and r["cached"] is True
    assert any(x["score"] == 0.12 for x in r["detections"])  # weak tram now shows


def test_class_subset_and_errors(client, image_id):
    assert client.post("/api/detect", json={"image_id": image_id, "class_ids": []}).status_code == 400
    assert client.post("/api/detect", json={"image_id": 424242}).status_code == 404


def test_detect_without_labels_is_an_error(client):
    pid = client.post("/api/projects", json={"name": "empty-" + os.urandom(3).hex()}).json()["id"]
    buf = io.BytesIO(); Image.new("RGB", (50, 50)).save(buf, "JPEG")
    iid = client.post(f"/api/projects/{pid}/images", files=[("files", ("e.jpg", buf.getvalue(), "image/jpeg"))]).json()[0]["id"]
    r = client.post("/api/detect", json={"image_id": iid})
    assert r.status_code == 400 and "labels" in r.json()["detail"]


def test_new_domain_new_labels_use_their_own_prompts(client):
    """Any labels work: the prompt sent to the detector is the label's prompt or its name."""
    seen = {}

    class Spy:
        def detect(self, image, queries, names=None):
            seen["queries"] = list(queries)
            seen["names"] = names
            return {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "labels": np.zeros(0, dtype=int)}
    main.detector_service = DetectorService(backend=Spy())
    pid = client.post("/api/projects", json={"name": "cells-" + os.urandom(3).hex()}).json()["id"]
    client.post(f"/api/projects/{pid}/classes", json={"name": "red_blood_cell"})
    client.post(f"/api/projects/{pid}/classes", json={"name": "wbc", "prompt": "a white blood cell"})
    buf = io.BytesIO(); Image.new("RGB", (60, 60)).save(buf, "JPEG")
    iid = client.post(f"/api/projects/{pid}/images", files=[("files", ("c.jpg", buf.getvalue(), "image/jpeg"))]).json()[0]["id"]
    assert client.post("/api/detect", json={"image_id": iid}).status_code == 200
    assert seen["queries"] == ["red blood cell", "a white blood cell"]
    assert seen["names"] == ["red_blood_cell", "wbc"]  # label names are passed on (fine-tuned models match by name)


def test_cross_class_suppression():
    from app.detector import DetectorService
    import numpy as np
    from PIL import Image
    import tempfile, os

    class Fake:
        def detect(self, image, queries, names=None):
            return {"boxes": np.array([[10, 10, 50, 50], [12, 12, 50, 50]], float),
                    "scores": np.array([0.9, 0.5]), "labels": np.array([0, 1])}
    svc = DetectorService(backend=Fake())
    f = tempfile.NamedTemporaryFile(suffix=".png", delete=False); Image.new("RGB", (100, 100)).save(f.name)
    r = svc.detect(1, f.name, {1: "a", 2: "b"}, 0.3)
    os.unlink(f.name)
    assert len(r["detections"]) == 1 and r["detections"][0]["class_id"] == 1


def test_offsets_lower_threshold_per_class():
    import numpy as np, tempfile, os
    from PIL import Image
    from app.detector import DetectorService

    class Fake:
        def detect(self, image, queries, names=None):
            return {"boxes": np.array([[10, 10, 30, 60]], float), "scores": np.array([0.2]), "labels": np.array([0])}
    svc = DetectorService(backend=Fake())
    f = tempfile.NamedTemporaryFile(suffix=".png", delete=False); Image.new("RGB", (100, 100)).save(f.name)
    assert svc.detect(7, f.name, {1: "a person"}, 0.3)["detections"] == []
    assert len(svc.detect(7, f.name, {1: "a person"}, 0.3, offsets={1: -0.12})["detections"]) == 1
    os.unlink(f.name)
