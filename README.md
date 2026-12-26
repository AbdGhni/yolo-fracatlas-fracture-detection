# Détection de fractures sur radiographies : YOLOv8 sur FracAtlas

Un détecteur d'objets (YOLOv8s, une seule classe : fracture) entraîné sur le jeu de radiographies musculo-squelettiques FracAtlas, et évalué à deux niveaux : la détection par boîtes, et la question clinique plus simple « cette image contient-elle une fracture ? ».

C'est un projet d'apprentissage, pas un dispositif médical. L'entraînement est court (60 époques, une graine) et le modèle n'a pas fini d'apprendre (voir les limites).

## Données

- FracAtlas (Abedeen et al., 2023, Scientific Data), 4 083 radiographies, licence CC BY 4.0. Source : https://figshare.com/articles/dataset/The_dataset/22363012
- 719 images montrent une fracture et ont des boîtes annotées, 3 364 n'en montrent pas.
- **Défaut trouvé après publication :** deux radios avec fracture du jeu de test (IMG0003375, IMG0003376) sont aussi rangées dans le dossier « sans fracture » du jeu d'origine. Dans les résultats ci-dessous, elles étaient donc aussi présentes, mal étiquetées, dans l'entraînement et la validation. `src/prepare_data.py` les retire désormais ; un réentraînement sur trois graines est en cours (`protocole_graines.md`).
- La répartition officielle (574 / 82 / 63) ne concerne que les images avec fracture. Les 3 364 images sans fracture sont réparties avec les mêmes proportions (graine 0) : 2 687 / 384 / 295.

| Jeu | Avec fracture | Sans fracture | Total |
|---|---|---|---|
| entraînement | 574 | 2 687 | 3 261 |
| validation | 82 | 384 | 466 |
| test | 63 | 295 | 358 |

- 59 images JPEG du jeu sont tronquées de quelques octets (illisibles pour OpenCV). `src/prepare_data.py` les ré-encode (qualité 95) et affiche leur liste.

## Méthode

- `src/prepare_data.py` : conversion au format YOLO, tableau `index.csv` (région anatomique, matériel).
- `src/train.py` : ultralytics YOLOv8s préentraîné COCO, 60 époques (puis 150 avec `--epochs 150 --patience 25`), images 640 px, batch 16, graine 0, retournement horizontal, pas de variation de teinte ou de saturation (images en niveaux de gris).
- `src/evaluate.py` : tout est calculé sur le jeu de test, utilisé une fois par modèle, avec le meilleur point de contrôle choisi sur la validation. Le seuil de décision (0,028) est choisi sur la validation par l'indice de Youden et appliqué tel quel au test.
- Reproduction : `notebooks/yolo_colab.ipynb` (GPU T4, environ 1 h 10 d'entraînement).

## Résultats

Deux entraînements ont été faits, identiques sauf la durée : 60 époques, puis 150 époques avec une patience de 25. Les deux sont rapportés, parce que le second n'a pas donné ce qu'on attendait.

Jeu de test, 358 images dont 63 avec fracture, le seuil étant choisi sur la validation puis appliqué tel quel :

| Mesure | 60 époques | 150 époques |
|---|---|---|
| AUROC au niveau image | 0,924 [0,884–0,957] | 0,863 [0,802–0,919] |
| Sensibilité au seuil choisi | 73,0 % | 71,4 % |
| Spécificité | 92,5 % | 90,8 % |
| Images avec au moins une fracture localisée (IoU ≥ 0,5) | 52,4 % | 46,0 % |
| mAP50 (boîtes) | 0,353 | 0,341 |
| mAP50-95 (boîtes) | 0,153 | 0,139 |
| Précision / rappel au F1 maximal (sur le test) | 0,590 / 0,319 | 0,606 / 0,357 |
| Fausses boîtes par image sans fracture | 0,125 | 0,119 |

Sur la validation : AUROC 0,903 puis 0,891, rappel de localisation 58,5 % puis 56,1 %.

![Courbe comparée](results_150epoques/courbe_comparee.png)

**Entraîner plus longtemps n'a pas amélioré le modèle, et c'est le résultat le plus intéressant de ce dépôt.** Le raisonnement initial était pourtant raisonnable : à la 60e époque la mAP50 de validation montait encore et l'arrêt anticipé ne s'était pas déclenché, donc le modèle semblait sous-entraîné. Avec 150 époques, la mAP50 de validation monte effectivement de 0,414 à 0,456 (maximum 0,4564 à la 143e époque). Mais rien d'autre ne suit : l'AUROC image du test perd 6 points, le rappel de localisation en perd 6, et la mAP50 du test baisse légèrement.

Deux lectures possibles, et je ne peux pas trancher entre les deux avec ces données :

- **Le bruit domine.** Les intervalles de confiance des deux AUROC se recouvrent largement (0,884–0,957 contre 0,802–0,919). Avec 63 images positives au test, un écart de 6 points n'est pas distinguable du hasard d'échantillonnage. Dans ce cas, la conclusion n'est pas « c'est pire » mais « ce jeu de test ne permet pas de les départager ».
- **La métrique optimisée n'est pas la bonne.** ultralytics choisit le meilleur point de contrôle sur une mAP de validation (mAP50-95 dans la version 8.4.248 ; la version du premier entraînement n'a pas été notée). Cette famille de mesures s'améliore. Ce qui compte en pratique, savoir s'il y a une fracture et où, ne s'améliore pas. C'est un cas d'école de métrique de substitution qui décroche de l'objectif réel.

Le modèle de référence de ce dépôt reste donc celui à 60 époques. Chiffres complets : `results/metrics.json` et `results_150epoques/metrics.json`.

Rappel de localisation par région, à 60 époques : main 50 % (n = 36), jambe 56 % (n = 25), hanche 50 % (n = 2, trop peu pour conclure). À 150 époques : main 50 %, jambe 44 %, hanche 0 %.

Courbes d'entraînement du premier run : `results/courbes.png`, données dans `results/curve.csv`.

## Limites

- Pas d'identifiant de patient dans FracAtlas. Plusieurs radiographies d'un même patient ou d'une même blessure peuvent se retrouver à la fois dans l'entraînement et dans le test : les chiffres sont probablement optimistes.
- Un entraînement 2,5 fois plus long n'améliore pas le test (voir plus haut). Ce qui manque n'est donc probablement pas du temps de calcul, mais des données annotées : 574 images avec fracture à l'entraînement, c'est peu pour de la détection.
- Une seule graine par durée d'entraînement, un seul découpage. L'intervalle de confiance de l'AUROC ne reflète que l'échantillon de test, pas la variabilité entre exécutions, qui n'est pas mesurée ici et qui peut être du même ordre que l'écart observé entre les deux durées.
- 63 images positives au test : les chiffres par région sont très bruités. Les régions « hanche » et « épaule » sont presque absentes.
- Les images viennent de trois hôpitaux du Bangladesh. Rien ne dit que le modèle fonctionne sur d'autres appareils ou populations.
- Dans 52,4 % des images avec fracture (33 sur 63), au moins une fracture est localisée (IoU ≥ 0,5) ; dans près de la moitié, aucune ne l'est : le bon AUROC image ne doit pas être lu comme une bonne localisation.
- Les images sans fracture ne sont pas des images « normales » au sens clinique : elles peuvent présenter d'autres lésions ou du matériel (plâtre, implants).

## Licences

Code : MIT. Données FracAtlas : CC BY 4.0. La bibliothèque ultralytics (YOLOv8) est sous licence AGPL-3.0 : elle s'applique à ce qui l'utilise, à vérifier avant tout usage commercial.
