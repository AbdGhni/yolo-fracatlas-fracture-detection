"""Enregistre les prédictions par image (validation et test) d'un modèle, puis les mesures recalculées depuis ce fichier.

python src/predict.py --weights runs/graine0/weights/best.pt --seed 0 --out results_graines/graine0
"""
import argparse
import gzip
import json
import os
import shutil

import numpy as np
import torch
import ultralytics
from evaluate import pick_threshold, predict_split, summarize
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True); ap.add_argument("--root", default="yolo_data"); ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, required=True); ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--device", default="0")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
shutil.copy(os.path.join(os.path.dirname(a.weights), "..", "results.csv"), f"{a.out}/courbe.csv")
m = YOLO(a.weights)
P = {}
for s in ("valid", "test"):
    P[s] = [{**r, "boxes": [(list(b), c) for b, c in r["boxes"]], "gt": [list(g) for g in r["gt"]]} for r in predict_split(m, a.root, s, a.imgsz, a.device)]
with gzip.open(f"{a.out}/predictions.json.gz", "wt") as f:
    json.dump(P, f, separators=(",", ":"))
thr, rng = pick_threshold(P["valid"]), np.random.default_rng(0)
det = m.val(data=os.path.join(a.root, "fracatlas.yaml"), split="test", imgsz=a.imgsz, device=a.device, verbose=False, plots=False)
out = {"graine": a.seed, "carte": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu", "ultralytics": ultralytics.__version__, "torch": torch.__version__,
       "detection_test": {"mAP50": float(det.box.map50), "mAP50_95": float(det.box.map), "precision": float(det.box.mp), "rappel": float(det.box.mr)},
       "valid": summarize(P["valid"], thr, rng), "test": summarize(P["test"], thr, rng)}
json.dump(out, open(f"{a.out}/metrics.json", "w"), indent=1, ensure_ascii=False)
print("GRAINE", a.seed, "terminée")
