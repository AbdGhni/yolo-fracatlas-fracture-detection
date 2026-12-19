# Détection de fractures sur radiographies : YOLOv8 sur FracAtlas

Un détecteur d'objets (YOLOv8s, une seule classe : fracture) entraîné sur le jeu de radiographies musculo-squelettiques FracAtlas, et évalué à deux niveaux : la détection par boîtes, et la question clinique plus simple « cette image contient-elle une fracture ? ».

C'est un projet d'apprentissage, pas un dispositif médical. L'entraînement est court (60 époques, une graine) et le modèle n'a pas fini d'apprendre (voir les limites).

## Données

- FracAtlas (Abedeen et al., 2023, Scientific Data), 4 083 radiographies, licence CC BY 4.0. Source : https://figshare.com/articles/dataset/The_dataset/22363012
- 717 images montrent une fracture et ont des boîtes annotées, 3 364 n'en montrent pas.
- La répartition officielle (574 / 82 / 63) ne concerne que les images avec fracture. Les 3 364 images sans fracture sont réparties avec les mêmes proportions (graine 0) : 2 687 / 384 / 295.

| Jeu | Avec fracture | Sans fracture | Total |
|---|---|---|---|
| entraînement | 574 | 2 687 | 3 261 |
| validation | 82 | 384 | 466 |
| test | 63 | 295 | 358 |

- 59 images JPEG du jeu sont tronquées de quelques octets (illisibles pour OpenCV). `src/prepare_data.py` les ré-encode (qualité 95) et affiche leur liste.

## Méthode

- `src/prepare_data.py` : conversion au format YOLO, tableau `index.csv` (région anatomique, matériel).
- `src/train.py` : ultralytics YOLOv8s préentraîné COCO, 60 époques, images 640 px, batch 16, graine 0, retournement horizontal, pas de variation de teinte ou de saturation (images en niveaux de gris).
- `src/evaluate.py` : tout est calculé sur le jeu de test, utilisé une seule fois, avec le meilleur point de contrôle choisi sur la validation. Le seuil de décision (0,028) est choisi sur la validation par l'indice de Youden et appliqué tel quel au test.
- Reproduction : `notebooks/yolo_colab.ipynb` (GPU T4, environ 1 h 10 d'entraînement).

## Résultats (jeu de test, 358 images, une seule exécution)

Question « y a-t-il une fracture dans l'image ? » (score = confiance maximale des boîtes) :

| Mesure | Valeur |
|---|---|
| AUROC | 0,924 (IC 95 % bootstrap 0,884 à 0,957) |
| Sensibilité au seuil choisi | 73,0 % (46 / 63) |
| Spécificité au seuil choisi | 92,5 % |

Localisation et détection :

| Mesure | Valeur |
|---|---|
| Fractures retrouvées avec une boîte à IoU ≥ 0,5 | 52,4 % (33 / 63) |
| Fausses boîtes par image sans fracture | 0,125 |
| mAP50 (boîtes) | 0,353 |
| mAP50-95 (boîtes) | 0,153 |
| Précision / rappel au seuil de confiance par défaut | 0,590 / 0,319 |

Rappel de localisation par région : main 50 % (n = 36), jambe 56 % (n = 25), hanche 50 % (n = 2, trop peu pour conclure).

Sur la validation, les chiffres sont proches (AUROC 0,903, sensibilité 76,8 %, spécificité 93,2 %), ce qui indique que le seuil ne s'est pas ajusté au hasard sur la validation.

Courbes d'entraînement : `results/courbes.png`, données dans `results/curve.csv`. Mesures complètes : `results/metrics.json`.

## Limites

- Pas d'identifiant de patient dans FracAtlas. Plusieurs radiographies d'un même patient ou d'une même blessure peuvent se retrouver à la fois dans l'entraînement et dans le test : les chiffres sont probablement optimistes.
- Le modèle n'a pas convergé : le mAP50 de validation monte encore à l'époque 60 (0,414) et l'arrêt anticipé ne s'est pas déclenché. Un entraînement plus long ferait probablement mieux ; ce dépôt ne le démontre pas.
- Une seule graine, un seul découpage, pas d'écart-type entre exécutions. L'intervalle de confiance de l'AUROC ne reflète que l'échantillon de test.
- 63 images positives au test : les chiffres par région sont très bruités. Les régions « hanche » et « épaule » sont presque absentes.
- Les images viennent de trois hôpitaux du Bangladesh. Rien ne dit que le modèle fonctionne sur d'autres appareils ou populations.
- Moins de la moitié des fractures sont localisées correctement (IoU ≥ 0,5) : le bon AUROC image ne doit pas être lu comme une bonne localisation.
- Les images sans fracture ne sont pas des images « normales » au sens clinique : elles peuvent présenter d'autres lésions ou du matériel (plâtre, implants).

## Licences

Code : MIT. Données FracAtlas : CC BY 4.0. La bibliothèque ultralytics (YOLOv8) est sous licence AGPL-3.0 : elle s'applique à ce qui l'utilise, à vérifier avant tout usage commercial.
