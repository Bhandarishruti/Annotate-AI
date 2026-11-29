"""Dataset exporters: COCO, YOLO (detection), Pascal VOC.

All functions take plain dicts and return {archive_path: bytes}, so they are
easy to unit-test. Only `accepted` annotations are exported.
"""
import json
from xml.sax.saxutils import escape


def _flat(polygon):
    return [round(c, 2) for pt in polygon for c in pt]


def to_coco(classes, images, annotations) -> dict:
    cats = [{"id": c["id"], "name": c["name"], "supercategory": "object"} for c in classes]
    imgs = [
        {"id": i["id"], "file_name": f"images/{i['filename']}", "width": i["width"], "height": i["height"]}
        for i in images
    ]
    anns = []
    for n, a in enumerate(annotations, start=1):
        x, y, w, h = a["bbox"]
        item = {
            "id": n,
            "image_id": a["image_id"],
            "category_id": a["class_id"],
            "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
            "area": round(w * h, 2),
            "iscrowd": 0,
        }
        if a.get("polygon"):
            item["segmentation"] = [_flat(a["polygon"])]
        else:
            item["segmentation"] = []
        anns.append(item)
    return {
        "info": {"description": "Exported by annotate-ai", "version": "1.0"},
        "images": imgs,
        "annotations": anns,
        "categories": cats,
    }


def to_yolo(classes, images, annotations) -> dict:
    index = {c["id"]: i for i, c in enumerate(classes)}  # YOLO uses 0-based contiguous ids
    by_img: dict[int, list] = {}
    for a in annotations:
        by_img.setdefault(a["image_id"], []).append(a)
    files: dict[str, bytes] = {}
    for img in images:
        lines = []
        for a in by_img.get(img["id"], []):
            x, y, w, h = a["bbox"]
            cx, cy = (x + w / 2) / img["width"], (y + h / 2) / img["height"]
            lines.append(
                f"{index[a['class_id']]} {cx:.6f} {cy:.6f} {w / img['width']:.6f} {h / img['height']:.6f}"
            )
        stem = img["filename"].rsplit(".", 1)[0]
        files[f"labels/{stem}.txt"] = ("\n".join(lines) + ("\n" if lines else "")).encode()
    files["classes.txt"] = ("\n".join(c["name"] for c in classes) + "\n").encode()
    names = "\n".join(f"  {i}: {c['name']}" for i, c in enumerate(classes))
    files["data.yaml"] = f"path: .\ntrain: images\nval: images\nnames:\n{names}\n".encode()
    return files


def to_voc(classes, images, annotations) -> dict:
    names = {c["id"]: c["name"] for c in classes}
    by_img: dict[int, list] = {}
    for a in annotations:
        by_img.setdefault(a["image_id"], []).append(a)
    files: dict[str, bytes] = {}
    for img in images:
        objs = []
        for a in by_img.get(img["id"], []):
            x, y, w, h = a["bbox"]
            objs.append(
                "  <object>\n"
                f"    <name>{escape(names[a['class_id']])}</name>\n"
                "    <pose>Unspecified</pose><truncated>0</truncated><difficult>0</difficult>\n"
                f"    <bndbox><xmin>{round(x)}</xmin><ymin>{round(y)}</ymin>"
                f"<xmax>{round(x + w)}</xmax><ymax>{round(y + h)}</ymax></bndbox>\n"
                "  </object>"
            )
        xml = (
            "<annotation>\n"
            f"  <filename>{escape(img['filename'])}</filename>\n"
            f"  <size><width>{img['width']}</width><height>{img['height']}</height><depth>3</depth></size>\n"
            + "\n".join(objs)
            + "\n</annotation>\n"
        )
        stem = img["filename"].rsplit(".", 1)[0]
        files[f"annotations/{stem}.xml"] = xml.encode()
    return files


def build(fmt: str, classes, images, annotations) -> dict:
    if fmt == "coco":
        return {"annotations.json": json.dumps(to_coco(classes, images, annotations), indent=1).encode()}
    if fmt == "yolo":
        return to_yolo(classes, images, annotations)
    if fmt == "voc":
        return to_voc(classes, images, annotations)
    raise ValueError(f"unknown format {fmt}")
