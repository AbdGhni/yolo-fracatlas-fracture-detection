"""Contrôle ajouté après l'entraînement : radios identiques (mêmes pixels) sous des noms différents.

python src/doublons.py --root yolo_data
"""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import os

from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser(); ap.add_argument("--root", default="yolo_data"); a = ap.parse_args()
G = collections.defaultdict(list)
for r in csv.DictReader(open(f"{a.root}/index.csv")):
    im = Image.open(os.path.join(a.root, "images", r["split"], r["image"])).convert("L")
    G[hashlib.sha256(f"{im.size}".encode() + im.tobytes()).hexdigest()].append((r["split"], r["image"], int(r["fractured"])))
D = [sorted(v) for v in G.values() if len(v) > 1]
fuite = sorted({i for v in D for s, i, _ in v if s == "test" and any(t != "test" for t, _, _ in v)})
out = {"groupes": len(D), "images": sum(map(len, D)), "groupes_a_cheval": sum(len({s for s, _, _ in v}) > 1 for v in D),
       "test_avec_copie_ailleurs": fuite, "dont_avec_fracture": sum(y for v in D for s, i, y in v if i in fuite),
       "copie_dans_train": sum(any(s == "train" for s, _, _ in v) for v in D for t, i, _ in v if i in fuite),
       "etiquettes_contradictoires": [v for v in D if len({y for _, _, y in v}) > 1], "auroc_test": {}, "accord_graines": {}}
S = {}
for g in range(3):
    P = json.load(gzip.open(f"results_graines/graine{g}/predictions.json.gz", "rt"))["test"]; S[g] = P
    f = lambda q: round(float(roc_auc_score([r["y"] for r in q], [r["score"] for r in q])), 4)
    out["auroc_test"][f"graine{g}"] = {"publiee": f(P), "sans_les_copies": f([r for r in P if r["image"] not in fuite]),
        "sensibilite_au_seuil_0.010": round(sum(r["score"] >= .01 for r in P if r["y"]) / 63, 4)}
for i, j in ((0, 1), (0, 2), (1, 2)):
    out["accord_graines"][f"{i}-{j}"] = {n: round(float(spearmanr([r["score"] for r in S[i] if r["y"] in k], [r["score"] for r in S[j] if r["y"] in k])[0]), 3)
                                         for n, k in (("toutes", (0, 1)), ("avec_fracture", (1,)), ("sans_fracture", (0,)))}
json.dump(out, open("results_graines/doublons.json", "w"), indent=1); print(json.dumps(out, indent=1))
