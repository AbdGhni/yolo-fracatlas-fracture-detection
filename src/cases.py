"""Range les images de test en groupes (graine 0, seuil choisi sur la validation) et désigne l'image médiane de chacun.

Règle écrite dans protocole_graines.md avant l'entraînement. python src/cases.py --pred results_graines/graine0
"""
import argparse
import gzip
import json

from cases_util import iou

ap = argparse.ArgumentParser(); ap.add_argument("--pred", default="results_graines/graine0"); a = ap.parse_args()
P = json.load(gzip.open(f"{a.pred}/predictions.json.gz", "rt")); M = json.load(open(f"{a.pred}/metrics.json")); seuil = M["test"]["seuil"]

G = {k: [] for k in ("localisee", "mauvais_endroit", "manquee", "fausse_alerte", "saine_sans_alerte")}
for r in P["test"]:
    garde = [(b, c) for b, c in r["boxes"] if c >= seuil]
    if r["gt"]:
        k = "manquee" if not garde else "localisee" if any(iou(b, g) >= 0.5 for b, _ in garde for g in r["gt"]) else "mauvais_endroit"
    else:
        k = "fausse_alerte" if garde else "saine_sans_alerte"
    G[k].append({"image": r["image"], "score": r["score"], "boites": garde, "verite": r["gt"]})
out = {"seuil": seuil, "effectifs": {k: len(v) for k, v in G.items()}, "cas": {}}
for k in list(G)[:4]:
    v = sorted(G[k], key=lambda r: (r["score"], r["image"]))
    out["cas"][k] = v[(len(v) - 1) // 2] if v else None
json.dump(out, open(f"{a.pred}/cas.json", "w"), indent=1)
print(json.dumps(out, indent=1))
