"""Entraîne YOLO sur FracAtlas (détection d'une seule classe : fracture)."""
import argparse
import os

from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="yolo_data/fracatlas.yaml")
ap.add_argument("--model", default="yolov8s.pt")
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--project", default="runs")
ap.add_argument("--name", default="fracatlas_yolov8s")
ap.add_argument("--device", default="0"); ap.add_argument("--patience", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
YOLO(a.model).train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, patience=a.patience, seed=a.seed,
                    project=os.path.abspath(a.project), name=a.name, device=a.device, workers=2, exist_ok=True,
                    fliplr=0.5, flipud=0.0, mosaic=1.0, hsv_h=0.0, hsv_s=0.0)   # radios en niveaux de gris : pas de teinte/saturation
