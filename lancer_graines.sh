#!/bin/bash
# Prépare les données puis entraîne les trois graines. Une graine déjà terminée n'est pas refaite.
nvidia-smi -L; git rev-parse HEAD
pip install -q ultralytics==8.4.248
if [ ! -f yolo_data/index.csv ]; then
  mkdir -p data && curl -sSL -o data/FracAtlas.zip https://ndownloader.figshare.com/files/65518038 && unzip -q -o data/FracAtlas.zip -d data
  python src/prepare_data.py --root data --out yolo_data
fi
for g in 0 1 2; do
  [ -f graine$g.tgz ] && continue
  python src/train.py --seed $g --name graine$g > journal_$g.txt 2>&1 || tail -30 journal_$g.txt
  if python src/predict.py --weights runs/graine$g/weights/best.pt --seed $g --out results_graines/graine$g >> journal_$g.txt 2>&1; then
    tar czf graine$g.tgz results_graines/graine$g && ls -l graine$g.tgz && sha256sum graine$g.tgz
  else
    tail -30 journal_$g.txt
  fi
  date
done
