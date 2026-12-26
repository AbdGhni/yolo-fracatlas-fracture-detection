"""Construit le jeu YOLO (images + étiquettes) à partir de FracAtlas.

- Radiographies avec fracture : découpage officiel du jeu (Utilities/Fracture Split : 574 / 82 / 63).
- Radiographies sans fracture (3 364) : le jeu ne fournit pas de découpage, on applique les mêmes proportions
  avec une graine fixe. Elles servent de négatifs (aucune boîte).
- FracAtlas n'a pas d'identifiant patient : des radios du même patient ont pu tomber dans des jeux différents.
"""
import argparse
import csv
import os
import random
import shutil

from PIL import Image, ImageFile

SEED = 0
repaired = []


def copy_image(src, dst):
    """Copie l'image ; si le JPEG est tronqué (quelques octets manquants), la ré-encode (qualité 95)."""
    try:
        with Image.open(src) as im: im.load()
        shutil.copy(src, dst)
    except OSError:
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        with Image.open(src) as im:
            im.load(); im.convert(im.mode).save(dst, quality=95)
        ImageFile.LOAD_TRUNCATED_IMAGES = False
        repaired.append(os.path.basename(src))


def main(root, out):
    fa = os.path.join(root, "FracAtlas")
    split_dir = os.path.join(fa, "Utilities", "Fracture Split")
    ids = {s: [r["image_id"] for r in csv.DictReader(open(os.path.join(split_dir, s + ".csv")))] for s in ("train", "valid", "test")}
    neg = sorted(os.listdir(os.path.join(fa, "images", "Non_fractured")))
    random.Random(SEED).shuffle(neg)
    tot = sum(len(v) for v in ids.values())
    n_tr, n_va = round(len(neg) * len(ids["train"]) / tot), round(len(neg) * len(ids["valid"]) / tot)
    nsplit = {"train": neg[:n_tr], "valid": neg[n_tr:n_tr + n_va], "test": neg[n_tr + n_va:]}
    # deux radios avec fracture sont aussi rangées dans Non_fractured : on retire ces copies mal étiquetées
    pos = set(sum(ids.values(), []))
    nsplit = {s: [n for n in v if n not in pos] for s, v in nsplit.items()}
    meta = {r["image_id"]: r for r in csv.DictReader(open(os.path.join(fa, "dataset.csv")))}
    rows = []
    for s in ("train", "valid", "test"):
        os.makedirs(os.path.join(out, "images", s), exist_ok=True); os.makedirs(os.path.join(out, "labels", s), exist_ok=True)
        for name, sub in [(n, "Fractured") for n in ids[s]] + [(n, "Non_fractured") for n in nsplit[s]]:
            copy_image(os.path.join(fa, "images", sub, name), os.path.join(out, "images", s, name))
            lab = os.path.join(fa, "Annotations", "YOLO", name[:-4] + ".txt")
            dst = os.path.join(out, "labels", s, name[:-4] + ".txt")
            if sub == "Fractured" and os.path.exists(lab): shutil.copy(lab, dst)
            else: open(dst, "w").close()
            m = meta[name]
            region = next((k for k in ("hand", "leg", "hip", "shoulder", "mixed") if m[k] == "1"), "autre")
            rows.append((s, name, int(sub == "Fractured"), region, m["hardware"]))
    with open(os.path.join(out, "index.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["split", "image", "fractured", "region", "hardware"]); w.writerows(rows)
    open(os.path.join(out, "fracatlas.yaml"), "w").write(f"path: {os.path.abspath(out)}\ntrain: images/train\nval: images/valid\ntest: images/test\nnames:\n  0: fracture\n")
    for s in ("train", "valid", "test"):
        print(s, len(ids[s]), "avec fracture +", len(nsplit[s]), "sans")
    print(len(repaired), "images JPEG tronquées ré-encodées :", " ".join(sorted(repaired)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", default="yolo_data")
    a = ap.parse_args(); main(a.root, a.out)
