"""Mesure ajoutée après avoir vu les cas : combien de boîtes le modèle trace-t-il, et la plus sûre est-elle la bonne ?

Hors protocole, descriptif. python src/posthoc.py
"""
import gzip
import json

import numpy as np
from cases_util import iou

out = {}
for g in range(3):
    d = f"results_graines/graine{g}"
    P = json.load(gzip.open(f"{d}/predictions.json.gz", "rt"))["test"]; seuil = json.load(open(f"{d}/metrics.json"))["test"]["seuil"]
    n, tete, tout = [], [], []
    for r in P:
        if not r["y"]: continue
        b = sorted((q for q in r["boxes"] if q[1] >= seuil), key=lambda q: -q[1])
        ok = [any(iou(q[0], v) >= 0.5 for v in r["gt"]) for q in b]
        n.append(len(b)); tout.append(any(ok)); tete.append(bool(ok and ok[0]))
    n, tout, tete = map(np.array, (n, tout, tete))
    out[f"graine{g}"] = {"images_avec_fracture": len(n), "localisees_par_une_boite_au_moins": int(tout.sum()), "localisees_par_la_boite_la_plus_sure": int(tete.sum()),
                         "boites_par_image_localisee_mediane": float(np.median(n[tout])), "boites_par_image_localisee_max": int(n[tout].max())}
json.dump(out, open("results_graines/posthoc.json", "w"), indent=1); print(json.dumps(out, indent=1))
