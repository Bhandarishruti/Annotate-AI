import io
import json
import os
import tempfile
import zipfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

os.environ["DATA_DIR"] = tempfile.mkdtemp()

from app import db  # noqa: E402  (after DATA_DIR is set)
from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _jpeg(w=200, h=100):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (120, 120, 120)).save(buf, "JPEG")
    return buf.getvalue()


LABELS = ["person", "bicycle", "cargo_bike", "e_scooter"]  # any labels: these are just test data


@pytest.fixture(scope="module")
def project_id(client):
    return client.post("/api/projects", json={"name": "Test project"}).json()["id"]


@pytest.fixture(scope="module")
def image_id(client, project_id):
    r = client.post(f"/api/projects/{project_id}/images", files=[("files", ("a.jpg", _jpeg(), "image/jpeg"))])
    assert r.status_code == 200
    iid = r.json()[0]["id"]
    for n in LABELS:
        assert client.post(f"/api/projects/{project_id}/classes", json={"name": n}).status_code == 200
    classes = client.get(f"/api/projects/{project_id}/classes").json()
    assert len(classes) == 4
    r = client.put(
        f"/api/images/{iid}/annotations",
        json=[
            {"class_id": classes[0]["id"], "bbox": [10, 20, 50, 40]},
            {"class_id": classes[3]["id"], "bbox": [100, 10, 60, 60],
             "polygon": [[100, 10], [160, 10], [160, 70], [100, 70]]},
            {"class_id": classes[1]["id"], "bbox": [0, 0, 5, 5], "status": "proposed"},
        ],
    )
    assert r.status_code == 200
    return iid


def test_rejects_bad_class(client, image_id):
    r = client.put(f"/api/images/{image_id}/annotations", json=[{"class_id": 999, "bbox": [0, 0, 1, 1]}])
    assert r.status_code == 400


def test_coco_export_valid(client, project_id, image_id, tmp_path):
    from pycocotools.coco import COCO

    r = client.get(f"/api/projects/{project_id}/export?format=coco")
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert any(n.startswith("images/") for n in z.namelist())
    data = json.loads(z.read("annotations.json"))
    assert len(data["annotations"]) == 2  # 'proposed' is not exported
    p = tmp_path / "a.json"
    p.write_text(json.dumps(data))
    coco = COCO(str(p))
    assert len(coco.getAnnIds()) == 2


def test_yolo_export(client, project_id, image_id):
    r = client.get(f"/api/projects/{project_id}/export?format=yolo")
    z = zipfile.ZipFile(io.BytesIO(r.content))
    label = [n for n in z.namelist() if n.startswith("labels/")][0]
    lines = z.read(label).decode().strip().splitlines()
    assert len(lines) == 2
    cls, cx, cy, w, h = lines[0].split()
    assert cls == "0" and abs(float(cx) - 35 / 200) < 1e-4 and abs(float(w) - 50 / 200) < 1e-4
    assert "names:" in z.read("data.yaml").decode()


def test_voc_export(client, project_id, image_id):
    r = client.get(f"/api/projects/{project_id}/export?format=voc")
    z = zipfile.ZipFile(io.BytesIO(r.content))
    xml = z.read([n for n in z.namelist() if n.endswith(".xml")][0]).decode()
    assert "<name>person</name>" in xml and "<xmax>60</xmax>" in xml


def test_events(client, image_id):
    client.post("/api/events", json={"image_id": image_id, "kind": "image_time", "payload": {"seconds": 3.2}})
    ev = client.get("/api/events").json()
    assert ev[-1]["payload"]["seconds"] == 3.2


def test_no_labels_in_a_fresh_project(client):
    pid = client.post("/api/projects", json={"name": "Fresh"}).json()["id"]
    assert client.get(f"/api/projects/{pid}/classes").json() == []


def test_labels_are_per_project(client, project_id):
    other = client.post("/api/projects", json={"name": "Other domain"}).json()["id"]
    r = client.post(f"/api/projects/{other}/classes", json={"name": "person", "prompt": "a pedestrian"})
    assert r.status_code == 200 and r.json()["prompt"] == "a pedestrian"
    # the same name is fine in another project, but not twice in one
    assert client.post(f"/api/projects/{other}/classes", json={"name": "person"}).status_code == 409
    assert len(client.get(f"/api/projects/{project_id}/classes").json()) == 4


def test_annotation_class_must_belong_to_the_image_project(client, image_id):
    other = client.post("/api/projects", json={"name": "Third"}).json()["id"]
    foreign = client.post(f"/api/projects/{other}/classes", json={"name": "x"}).json()["id"]
    r = client.put(f"/api/images/{image_id}/annotations", json=[{"class_id": foreign, "bbox": [0, 0, 5, 5]}])
    assert r.status_code == 400


def test_edit_and_delete_label(client):
    pid = client.post("/api/projects", json={"name": "Edit labels"}).json()["id"]
    cid = client.post(f"/api/projects/{pid}/classes", json={"name": "cat"}).json()["id"]
    r = client.patch(f"/api/classes/{cid}", json={"name": "kitten", "color": "#123456", "prompt": "a small cat"})
    assert r.json()["name"] == "kitten" and r.json()["prompt"] == "a small cat"
    iid = client.post(f"/api/projects/{pid}/images", files=[("files", ("c.jpg", _jpeg(), "image/jpeg"))]).json()[0]["id"]
    client.put(f"/api/images/{iid}/annotations", json=[{"class_id": cid, "bbox": [1, 1, 20, 20]}])
    assert client.delete(f"/api/classes/{cid}").status_code == 409  # still used
    assert client.delete(f"/api/classes/{cid}?force=true").json()["deleted_annotations"] == 1
    assert client.get(f"/api/projects/{pid}/classes").json() == []


def test_holdout_flag_and_project_counts(client):
    pid = client.post("/api/projects", json={"name": "Holdout"}).json()["id"]
    iid = client.post(f"/api/projects/{pid}/images", files=[("files", ("h.jpg", _jpeg(), "image/jpeg"))]).json()[0]["id"]
    assert client.get(f"/api/projects/{pid}/images").json()[0]["holdout"] is False
    assert client.patch(f"/api/images/{iid}", json={"holdout": True}).json()["holdout"] is True
    p = [p for p in client.get("/api/projects").json() if p["id"] == pid][0]
    assert p["n_images"] == 1 and p["n_labels"] == 0


def test_mark_all_as_test_images(client):
    pid = client.post("/api/projects", json={"name": "All test"}).json()["id"]
    for k in range(3):
        client.post(f"/api/projects/{pid}/images", files=[("files", (f"{k}.jpg", _jpeg(), "image/jpeg"))])
    assert client.post(f"/api/projects/{pid}/holdout", json={"holdout": True}).json()["images"] == 3
    assert all(i["holdout"] for i in client.get(f"/api/projects/{pid}/images").json())
    client.post(f"/api/projects/{pid}/holdout", json={"holdout": False})
    assert not any(i["holdout"] for i in client.get(f"/api/projects/{pid}/images").json())


def test_delete_project_removes_everything(client):
    pid = client.post("/api/projects", json={"name": "To delete"}).json()["id"]
    iid = client.post(f"/api/projects/{pid}/images", files=[("files", ("d.jpg", _jpeg(), "image/jpeg"))]).json()[0]["id"]
    assert client.delete(f"/api/projects/{pid}").json()["ok"]
    assert client.get(f"/api/projects/{pid}/images").status_code == 404
    assert client.get(f"/api/images/{iid}/file").status_code == 404


def test_duplicate_project_name(client):
    client.post("/api/projects", json={"name": "Same"})
    assert client.post("/api/projects", json={"name": "Same"}).status_code == 409


def test_legacy_database_is_migrated(tmp_path, monkeypatch):
    """A database from the single-project version keeps its images, labels and annotations."""
    import sqlite3
    from app import db as dbm

    monkeypatch.setattr(dbm, "DATA_DIR", tmp_path)
    monkeypatch.setattr(dbm, "IMAGE_DIR", tmp_path / "images")
    monkeypatch.setattr(dbm, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(dbm, "DB_PATH", tmp_path / "annotate.db")
    c = sqlite3.connect(tmp_path / "annotate.db")
    c.executescript("""
    CREATE TABLE classes (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE, color TEXT NOT NULL DEFAULT '#ff0000');
    CREATE TABLE images (id INTEGER PRIMARY KEY AUTOINCREMENT, filename TEXT NOT NULL UNIQUE, original_name TEXT NOT NULL,
        width INTEGER NOT NULL, height INTEGER NOT NULL, created_at REAL NOT NULL);
    CREATE TABLE annotations (id INTEGER PRIMARY KEY AUTOINCREMENT, image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
        class_id INTEGER NOT NULL REFERENCES classes(id), bbox TEXT NOT NULL, polygon TEXT,
        source TEXT NOT NULL DEFAULT 'manual', status TEXT NOT NULL DEFAULT 'accepted', score REAL);
    CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, image_id INTEGER, kind TEXT NOT NULL, payload TEXT NOT NULL DEFAULT '{}');
    INSERT INTO classes (id, name, color) VALUES (3, 'tram', '#111111'), (7, 'car', '#222222');
    INSERT INTO images (id, filename, original_name, width, height, created_at) VALUES (5, 'a.jpg', 'gold1.jpg', 10, 10, 0), (6, 'b.jpg', 'x.jpg', 10, 10, 0);
    INSERT INTO annotations (image_id, class_id, bbox) VALUES (5, 3, '[1,1,2,2]'), (6, 7, '[0,0,3,3]');
    """)
    c.commit(); c.close()
    (tmp_path / "gold_split.json").write_text('{"gold": ["gold1.jpg"], "assisted": []}')
    dbm.init()
    dbm.init()  # running it twice must be harmless
    conn = dbm.connect()
    proj = conn.execute("SELECT * FROM projects").fetchall()
    assert len(proj) == 1
    cls = {r["id"]: r["name"] for r in conn.execute("SELECT * FROM classes")}
    assert cls == {3: "tram", 7: "car"}  # ids unchanged
    assert conn.execute("SELECT COUNT(*) FROM images WHERE project_id=?", (proj[0]["id"],)).fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM annotations").fetchone()[0] == 2
    assert [r["original_name"] for r in conn.execute("SELECT original_name FROM images WHERE holdout=1")] == ["gold1.jpg"]


def test_training_set_excludes_holdout_and_proposals(client):
    from app import train

    pid = client.post("/api/projects", json={"name": "Train split"}).json()["id"]
    cid = client.post(f"/api/projects/{pid}/classes", json={"name": "thing"}).json()["id"]
    ids = [client.post(f"/api/projects/{pid}/images", files=[("files", (f"{k}.jpg", _jpeg(), "image/jpeg"))]).json()[0]["id"]
           for k in range(3)]
    for i in ids:
        client.put(f"/api/images/{i}/annotations", json=[{"class_id": cid, "bbox": [1, 1, 20, 20]}])
    client.put(f"/api/images/{ids[2]}/annotations", json=[{"class_id": cid, "bbox": [1, 1, 20, 20], "status": "proposed"}])
    client.patch(f"/api/images/{ids[1]}", json={"holdout": True})
    with db.connect() as c:
        samples, names = train.load_samples(c, pid)
    assert names == ["thing"] and len(samples) == 1  # one test image, one image with only a proposed box


def test_project_stats(client, project_id, image_id):
    s = client.get(f"/api/projects/{project_id}/stats").json()
    assert s["n_boxes"] == 2  # the proposed box is not counted
    assert sum(label["n"] for label in s["labels"]) == 2
    assert [label["name"] for label in s["labels"]] == LABELS
    assert s["sources"]["manual"] == 2 and s["n_test"] == 0
    assert client.get("/api/projects/9999/stats").status_code == 404
