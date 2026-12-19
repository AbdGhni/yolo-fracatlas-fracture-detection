"""Évalue le meilleur modèle : mAP de détection, détection au niveau image (AUROC) et rappel de localisation.

Le seuil de confiance de décision est choisi sur le jeu de validation (indice de Youden image-niveau),
puis appliqué tel quel au jeu de test.
"""
import argparse
import csv
import json
import os

import numpy as np
from PIL import ImageFile
from sklearn.metrics import roc_auc_score
from ultralytics import YOLO

ImageFile.LOAD_TRUNCATED_IMAGES = True   # une image du jeu est tronquée de quelques octets


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def gt_boxes(lab_path, w, h):
    out = []
    for l in open(lab_path).read().split("\n"):
        if l.strip():
            _, x, y, bw, bh = map(float, l.split()[:5])
            out.append(((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h))
    return out


def predict_split(model, root, split, imgsz, device):
    rows = [r for r in csv.DictReader(open(os.path.join(root, "index.csv"))) if r["split"] == split]
    res = []
    paths = [os.path.join(root, "images", split, r["image"]) for r in rows]
    def chunked():   # par paquets de 16 : une liste entière de chemins fait déborder la mémoire du GPU
        for i in range(0, len(paths), 16):
            yield from model.predict(paths[i:i + 16], imgsz=imgsz, conf=0.001, iou=0.6, device=device, verbose=False)
    for r, p in zip(rows, chunked()):
        h, w = p.orig_shape
        boxes = [(tuple(b.xyxy[0].tolist()), float(b.conf[0])) for b in p.boxes]
        res.append({"image": r["image"], "y": int(r["fractured"]), "region": r["region"],
                    "score": max([c for _, c in boxes], default=0.0), "boxes": boxes,
                    "gt": gt_boxes(os.path.join(root, "labels", split, r["image"][:-4] + ".txt"), w, h)})
    return res


def pick_threshold(res):
    y = np.array([r["y"] for r in res]); s = np.array([r["score"] for r in res])
    best, thr = -1, 0.25
    for t in np.unique(np.round(s, 3)):
        sens, spec = (s[y == 1] >= t).mean(), (s[y == 0] < t).mean()
        if sens + spec - 1 > best: best, thr = sens + spec - 1, float(t)
    return thr


def summarize(res, thr, rng, n_boot=1000):
    y = np.array([r["y"] for r in res]); s = np.array([r["score"] for r in res])
    sens, spec = float((s[y == 1] >= thr).mean()), float((s[y == 0] < thr).mean())
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): boots.append(roc_auc_score(y[i], s[i]))
    out = {"images": int(len(y)), "avec_fracture": int(y.sum()), "auroc_image": float(roc_auc_score(y, s)),
           "auroc_ic95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
           "seuil": thr, "sensibilite_image": sens, "specificite_image": spec}
    hit, byreg = [], {}
    for r in res:
        if r["y"] != 1: continue
        ok = any(c >= thr and any(iou(b, g) >= 0.5 for g in r["gt"]) for b, c in r["boxes"])
        hit.append(ok); byreg.setdefault(r["region"], []).append(ok)
    out["rappel_localisation_iou50"] = float(np.mean(hit))
    out["rappel_localisation_par_region"] = {k: {"n": len(v), "rappel": float(np.mean(v))} for k, v in sorted(byreg.items())}
    fp = [sum(c >= thr for _, c in r["boxes"]) for r in res if r["y"] == 0]
    out["boites_fausses_par_image_sans_fracture"] = float(np.mean(fp))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--root", default="yolo_data")
    ap.add_argument("--out", default="results"); ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--device", default="0")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    m = YOLO(a.weights); rng = np.random.default_rng(0)
    val, test = (predict_split(m, a.root, s, a.imgsz, a.device) for s in ("valid", "test"))
    thr = pick_threshold(val)
    det = m.val(data=os.path.join(a.root, "fracatlas.yaml"), split="test", imgsz=a.imgsz, device=a.device, verbose=False, plots=False)
    out = {"detection_test": {"mAP50": float(det.box.map50), "mAP50_95": float(det.box.map),
                              "precision": float(det.box.mp), "rappel": float(det.box.mr)},
           "valid": summarize(val, thr, rng), "test": summarize(test, thr, rng)}
    json.dump(out, open(os.path.join(a.out, "metrics.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))
