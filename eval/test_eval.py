import json
import sys
import sqlite3

import numpy as np

import common
import metrics
import sam_eval
import telemetry_report


def test_perfect_detector_has_ap_one():
    gt = {1: [(0, [10, 10, 50, 50]), (0, [100, 100, 40, 40])]}
    det = {1: [(0, [10, 10, 50, 50], 0.9), (0, [100, 100, 40, 40], 0.8)]}
    r = metrics.evaluate(gt, det, [0])
    assert r["mAP50"] == 1.0 and r["mAP"] == 1.0


def test_false_positive_lowers_ap_and_missing_gt_is_nan():
    gt = {1: [(0, [10, 10, 50, 50])]}
    det = {1: [(0, [300, 300, 20, 20], 0.95), (0, [10, 10, 50, 50], 0.6)]}
    r = metrics.evaluate(gt, det, [0, 1])
    assert 0.4 < r["per_class"][0]["ap50"] < 0.6  # FP ranked first: precision 0.5 at full recall
    assert r["per_class"][1]["ap50"] != r["per_class"][1]["ap50"]  # no GT for class 1 -> NaN, ignored in mean
    assert r["mAP50"] == r["per_class"][0]["ap50"]


def test_loose_box_counts_at_iou50_but_not_at_95():
    gt = {1: [(0, [0, 0, 100, 100])]}
    det = {1: [(0, [0, 0, 100, 70], 0.9)]}  # IoU 0.7
    r = metrics.evaluate(gt, det, [0])["per_class"][0]
    assert r["ap50"] == 1.0 and r["ap"] < 0.6


def test_pr_sweep_picks_a_threshold():
    gt = {1: [(0, [0, 0, 50, 50])]}
    det = {1: [(0, [0, 0, 50, 50], 0.8), (0, [200, 200, 30, 30], 0.2)]}
    sw = metrics.pr_sweep(gt, det, 0)
    best = max(sw, key=lambda r: r["f1"])
    assert best["f1"] == 1.0 and best["threshold"] > 0.2


def _db(tmp_path):
    """A small project database in the real schema: g.jpg is a test (hold-out) image, a.jpg a normal one."""
    sys.path.insert(0, str(common.ROOT / "backend"))
    from app import db as appdb

    c = sqlite3.connect(tmp_path / "annotate.db")
    c.row_factory = sqlite3.Row
    c.executescript(appdb.SCHEMA)
    c.executescript(
        """INSERT INTO projects (id, name, created_at) VALUES (1, 'p', 0);
           INSERT INTO classes (id, project_id, name, prompt) VALUES (0, 1, 'person', 'a pedestrian');
           INSERT INTO images (id, project_id, filename, original_name, width, height, created_at, holdout)
                VALUES (1, 1, 'g1.jpg', 'g.jpg', 100, 100, 0, 1), (2, 1, 'a1.jpg', 'a.jpg', 100, 100, 0, 0);"""
    )
    for i in range(4):  # gold: 4 boxes by hand, 80 s
        c.execute("INSERT INTO annotations(image_id,class_id,bbox,source,status) VALUES (1,0,'[0,0,1,1]','manual','accepted')")
    for i in range(4):  # assisted: 4 boxes, 20 s
        c.execute("INSERT INTO annotations(image_id,class_id,bbox,source,status) VALUES (2,0,'[0,0,1,1]',?, 'accepted')",
                  ("model" if i < 3 else "model_edited",))
    ev = lambda img, p: c.execute("INSERT INTO events(ts,image_id,kind,payload) VALUES (0,?, 'image_session', ?)", (img, json.dumps(p)))  # noqa: E731
    ev(1, {"seconds": 80, "proposals_shown": 0})
    ev(2, {"seconds": 20, "proposals_shown": 5, "proposals_accepted": 3, "proposals_edited": 1, "proposals_rejected": 1, "sam_clicks": 0})
    c.commit()
    return c


def test_telemetry_report(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA_DIR", tmp_path)
    rows = telemetry_report.build(_db(tmp_path), 1)
    text = telemetry_report.report(rows)
    assert "4.0x faster" in text and "75% less time" in text
    assert "accepted as proposed: 3 (60%)" in text


def _blob():
    g = np.zeros((60, 60), bool)
    g[10:50, 10:50] = True
    return g


def test_noc_counts_clicks_until_threshold():
    g = _blob()
    # a model whose mask only becomes the full object once it has seen 3 points
    def decode(points, labels):
        if len(points) >= 3:
            return g
        m = np.zeros_like(g); m[10:50, 10:30] = True
        return m
    ious = sam_eval.simulate_clicks(decode, g, 10)
    assert sam_eval.noc(ious, 0.85, 10) == 3 and len(ious) == 3


def test_noc_is_capped_when_never_reached():
    g = _blob()
    ious = sam_eval.simulate_clicks(lambda p, l: np.zeros_like(g), g, 5)
    assert sam_eval.noc(ious, 0.85, 5) == 5


def test_next_click_goes_to_missing_part_and_is_negative_for_leaks():
    g = _blob()
    pred = np.zeros_like(g); pred[10:50, 10:30] = True
    pts = sam_eval.deepest_point(g & ~pred)
    assert 30 <= pts[0] < 50


def test_assist_potential_simulation():
    import assist_potential
    gt = {1: [(0, [0, 0, 50, 50]), (0, [100, 100, 50, 50]), (0, [200, 0, 40, 40])]}
    det = {1: [(0, [0, 0, 50, 50], 0.9), (0, [100, 100, 50, 50], 0.8), (0, [300, 300, 20, 20], 0.7)]}
    r = assist_potential.simulate(gt, det, {0: 0.3}, 0.5, t_manual=6.0, t_accept=1.0, t_reject=1.0, classes=[0])
    assert (r["matched"], r["missed"], r["false"]) == (2, 1, 1)
    assert r["t_assist"] == 2 * 1.0 + 6.0 + 1.0 and r["t_manual_all"] == 18.0


def test_training_helpers_and_pool(tmp_path, monkeypatch):
    from app import train as ft

    assert ft.hflip([("car", [10, 5, 30, 20])], 100) == [("car", [60, 5, 30, 20])]
    assert ft.clip_box([-5, 10, 30, 500], 100, 200) == [0.0, 10.0, 25.0, 190.0]
    t = ft.coco_target(3, [("car", [0, 0, 1, 1]), ("car", [10, 10, 50, 50])], {"car": 2}, 100, 100)
    assert len(t["annotations"]) == 1 and t["annotations"][0]["category_id"] == 2  # sub-2px box dropped

    c = _db(tmp_path)
    s, names = ft.load_samples(c, 1)
    assert names == ["person"] and len(s) == 1 and len(s[0][3]) == 4  # the test image is not in the training pool
    c.execute("INSERT INTO images (id, project_id, filename, original_name, width, height, created_at) VALUES (3,1,'n1.jpg','new.jpg',100,100,0)")
    c.execute("INSERT INTO annotations(image_id,class_id,bbox,source,status) VALUES (3,0,'[0,0,5,5]','model','accepted')")
    assert len(ft.load_samples(c, 1)[0]) == 2  # normal images count, test images never


def test_class_rows_use_the_label_prompt(tmp_path):
    c = _db(tmp_path)
    names, prompts = common.class_rows(c, 1)
    assert names == {0: "person"} and prompts == {0: "a pedestrian"}
    assert [i["split"] for i in common.images_with_split(c, 1)] == ["gold", "assisted"]
    assert common.project_id(c) == 1


def test_cross_validated_thresholds_switch_off_bad_classes():
    import assist_potential as ap
    gt, det = {}, {}
    for i in range(6):
        gt[i] = [(0, [0, 0, 50, 50])]  # class 0: always found at high score, plus a low-score false alarm
        det[i] = [(0, [0, 0, 50, 50], 0.9), (0, [200, 200, 20, 20], 0.1),
                  (1, [300, 300, 20, 20], 0.8)]  # class 1: only false alarms
    per = ap.cross_validated(gt, det, [0, 1], 0.5, t_manual=6.0, t_accept=1.0, t_reject=1.0)
    assert per[0]["matched"] == 6 and per[0]["false"] == 0  # the 0.1 false alarm is cut off
    assert per[1]["false"] == 0 and all(t > 1 for t in per[1]["thr"])  # useless class is switched off


def test_ap30_forgives_loose_boxes_and_size_ratio_shows_it():
    gt = {1: [(0, [0, 0, 100, 100])]}
    det = {1: [(0, [20, 20, 60, 60], 0.9)]}  # model box inside the gold box: IoU 0.36
    r = metrics.evaluate(gt, det, [0])["per_class"][0]
    assert r["ap50"] == 0.0 and r["ap30"] == 1.0
    assert abs(metrics.size_ratio(gt, det, 0) - 100 * 100 / (60 * 60)) < 1e-9


def test_telemetry_cutoff_ignores_later_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "DATA_DIR", tmp_path)
    c = _db(tmp_path)
    c.execute("UPDATE events SET ts = 100")
    c.execute("INSERT INTO events(ts,image_id,kind,payload) VALUES (500, 1, 'image_session', ?)", (json.dumps({"seconds": 999}),))
    c.commit()
    assert telemetry_report.build(c)[0]["seconds"] + telemetry_report.build(c)[1]["seconds"] == 80 + 20 + 999  # no cutoff
    (tmp_path / "telemetry_cutoff.txt").write_text("300")
    assert sorted(r["seconds"] for r in telemetry_report.build(c)) == [20, 80]


def test_triage_scoring_and_duplicates():
    sys.path.insert(0, str(common.ROOT / "scripts"))
    import triage
    from PIL import Image
    assert triage.score({}, 25) is None and triage.score({"person": 30}, 25) is None  # nothing / too crowded
    assert triage.score({"e_scooter": 1}, 25) > triage.score({"car": 3}, 25)  # rare classes win
    a = Image.linear_gradient("L").rotate(90).resize((64, 64))
    b = a.point(lambda v: min(255, v + 5))  # same picture, slightly brighter
    c = a.transpose(Image.FLIP_LEFT_RIGHT)
    assert triage.hamming(triage.dhash(a), triage.dhash(b)) <= 2
    assert triage.hamming(triage.dhash(a), triage.dhash(c)) > 20
