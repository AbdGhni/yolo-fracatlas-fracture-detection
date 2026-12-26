# Détection de fractures sur radiographies : YOLOv8 sur FracAtlas

Un détecteur d'objets (YOLOv8s, une seule classe : fracture) entraîné sur le jeu de radiographies musculo-squelettiques FracAtlas, et évalué à deux niveaux : la détection par boîtes, et la question clinique plus simple « cette image contient-elle une fracture ? ».

C'est un projet d'apprentissage, pas un dispositif médical. **Résultat de référence, trois entraînements identiques à la graine près :** AUROC « y a-t-il une fracture ? » de 0,901 à 0,921 sur 358 images de test. Au moins une fracture est localisée dans 48 à 59 % des images qui en montrent. La sensibilité, elle, va de 62 à 84 % : le seuil d'alerte choisi sur 82 images avec fracture n'est pas stable.

## Données

- FracAtlas (Abedeen et al., 2023, Scientific Data), 4 083 radiographies, licence CC BY 4.0. Source : https://figshare.com/articles/dataset/The_dataset/22363012
- 719 images montrent une fracture et ont des boîtes annotées, 3 364 n'en montrent pas.
- **Défaut trouvé après publication :** deux radios avec fracture du jeu de test (IMG0003375, IMG0003376) sont aussi rangées dans le dossier « sans fracture » du jeu d'origine. `src/prepare_data.py` les retire désormais. Les trois graines ci-dessous ont été entraînées sans ces copies ; les deux premiers entraînements (60 et 150 époques), plus bas, les contenaient dans l'entraînement et la validation.
- **Autres doublons, trouvés après l'entraînement** (`src/doublons.py`, comparaison des pixels) : 163 radios forment 79 groupes d'images identiques sous des noms différents. 15 images de test, toutes étiquetées sans fracture, ont une copie exacte dans l'entraînement (11) ou la validation (4). L'une d'elles, IMG0004243, y est annotée avec une fracture (IMG0002886) : elle compte donc sans doute à tort comme fausse alerte. Sans ces 15 images, l'AUROC des trois graines serait de 0,926, 0,906 et 0,904. Les chiffres du protocole sont gardés tels quels.
- La répartition officielle (574 / 82 / 63) ne concerne que les images avec fracture. Les 3 364 images sans fracture sont réparties avec les mêmes proportions (graine 0).

| Jeu | Avec fracture | Sans fracture | Total |
|---|---|---|---|
| entraînement | 574 | 2 686 | 3 260 |
| validation | 82 | 383 | 465 |
| test | 63 | 295 | 358 |

- 59 images JPEG du jeu sont tronquées de quelques octets (illisibles pour OpenCV). `src/prepare_data.py` les ré-encode (qualité 95) et affiche leur liste.

## Méthode

- `src/prepare_data.py` : conversion au format YOLO, tableau `index.csv` (région anatomique, matériel).
- `src/train.py` : ultralytics YOLOv8s préentraîné COCO, 60 époques (puis 150 avec `--epochs 150 --patience 25`), images 640 px, batch 16, graine 0, retournement horizontal, pas de variation de teinte ou de saturation (images en niveaux de gris).
- `src/evaluate.py` : tout est calculé sur le jeu de test, utilisé une fois par modèle, avec le meilleur point de contrôle choisi sur la validation. Le seuil de décision est choisi sur la validation par l'indice de Youden et appliqué tel quel au test.
- `src/predict.py` : mêmes mesures, et enregistre les prédictions par image.
- Reproduction : `lancer_graines.sh` ou `notebooks/graines_colab.ipynb` (GPU T4, environ 1 h 05 par graine) ; `notebooks/yolo_colab.ipynb` pour les premiers entraînements.

## Résultats : trois graines

Protocole écrit et publié avant ces entraînements : [`protocole_graines.md`](protocole_graines.md), commit `a36c26d`. YOLOv8s, 60 époques, seule la graine change. Le seuil de chaque modèle est choisi sur la validation.

| Mesure sur le test | Graine 0 | Graine 1 | Graine 2 | Moyenne (min – max) |
|---|---|---|---|---|
| AUROC au niveau image | 0,921 [0,881–0,957] | 0,903 [0,857–0,944] | 0,901 [0,856–0,940] | 0,908 (0,901 – 0,921) |
| Seuil choisi sur la validation | 0,040 | 0,010 | 0,041 | |
| Sensibilité | 68,3 % | 84,1 % | 61,9 % | 71,4 % (61,9 – 84,1) |
| Spécificité | 94,9 % | 75,6 % | 94,2 % | 88,2 % (75,6 – 94,9) |
| Images avec au moins une fracture localisée (IoU ≥ 0,5) | 52,4 % | 58,7 % | 47,6 % | 52,9 % (47,6 – 58,7) |
| mAP50 (boîtes) | 0,300 | 0,366 | 0,327 | 0,331 (0,300 – 0,366) |
| Fausses boîtes par image sans fracture | 0,085 | 0,492 | 0,071 | 0,216 (0,071 – 0,492) |

- **L'AUROC bouge de 2 points entre graines.** Le 0,924 publié auparavant, obtenu avec les deux copies mal étiquetées, est un peu au-dessus des trois.
- **La sensibilité bouge de 22 points**, avec la spécificité en miroir. L'écart vient surtout du seuil : au même seuil de 0,010, les trois modèles atteignent 84 % (calcul hors protocole). Le classement des images avec fracture se ressemble d'une graine à l'autre (Spearman 0,85 à 0,87), celui des images sans fracture beaucoup moins (0,47 à 0,53). Un seul entraînement ne suffit pas pour annoncer une sensibilité.
- L'étendue entre graines (2 points d'AUROC) est plus petite que l'écart de 6 points observé entre 60 et 150 époques. Trois graines ne permettent pas de test, et rien ne dit que la variabilité est la même à 150 époques.

**La mesure de localisation est généreuse** (constat fait après avoir vu les images, hors protocole). Elle compte une image comme localisée dès qu'une boîte retenue est bonne, quel que soit le nombre d'autres boîtes : le modèle en trace jusqu'à 18. Si l'on ne garde que la boîte la plus sûre, la fracture est localisée dans 28, 31 et 27 images sur 63 (44, 49 et 43 %).

Fichiers : mesures, courbes et prédictions par image dans `results_graines/`, poids de la graine 0 dans `poids/`. `src/cases.py` désigne les quatre images montrées dans le portfolio, par une règle écrite avant l'entraînement.

## Premiers entraînements : 60 contre 150 époques

Ces deux entraînements contenaient les deux copies mal étiquetées décrites plus haut. Ils sont identiques sauf la durée : 60 époques, puis 150 époques avec une patience de 25. Les deux sont rapportés, parce que le second n'a pas donné ce qu'on attendait.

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

**Entraîner plus longtemps n'a pas amélioré le modèle, et c'est le résultat le plus intéressant de ce dépôt.** Le raisonnement initial se défendait pourtant : à la 60e époque la mAP50 de validation montait encore et l'arrêt anticipé ne s'était pas déclenché, donc le modèle semblait sous-entraîné. Avec 150 époques, la mAP50 de validation monte effectivement de 0,414 à 0,456 (maximum 0,4564 à la 143e époque). Mais rien d'autre ne suit : l'AUROC image du test perd 6 points, le rappel de localisation en perd 6, et la mAP50 du test baisse légèrement.

Deux lectures possibles, et je ne peux pas trancher entre les deux avec ces données :

- **Le bruit domine.** Les intervalles de confiance des deux AUROC se recouvrent largement (0,884–0,957 contre 0,802–0,919). Avec 63 images positives au test, un écart de 6 points n'est pas distinguable du hasard d'échantillonnage. Dans ce cas, la conclusion n'est pas « c'est pire » mais « ce jeu de test ne permet pas de les départager ».
- **La métrique optimisée n'est pas la bonne.** ultralytics choisit le meilleur point de contrôle sur une mAP de validation (mAP50-95 dans la version 8.4.248 ; la version du premier entraînement n'a pas été notée). Cette famille de mesures s'améliore. Ce qui compte en pratique, savoir s'il y a une fracture et où, ne s'améliore pas. C'est un cas d'école de métrique de substitution qui décroche de l'objectif réel.

La référence de ce dépôt reste donc 60 époques, aujourd'hui avec les trois graines ci-dessus. Chiffres complets : `results/metrics.json` et `results_150epoques/metrics.json`.

Rappel de localisation par région, à 60 époques : main 50 % (n = 36), jambe 56 % (n = 25), hanche 50 % (n = 2, trop peu pour conclure). À 150 époques : main 50 %, jambe 44 %, hanche 0 %.

Courbes d'entraînement du premier run : `results/courbes.png`, données dans `results/curve.csv`.

## Limites

- Pas d'identifiant de patient dans FracAtlas. Plusieurs radiographies d'un même patient ou d'une même blessure peuvent se retrouver à la fois dans l'entraînement et dans le test : les chiffres sont probablement optimistes.
- Un entraînement 2,5 fois plus long n'améliore pas le test (voir plus haut). Ce qui manque n'est donc probablement pas du temps de calcul, mais des données annotées : 574 images avec fracture à l'entraînement, c'est peu pour de la détection.
- Un seul découpage. Trois graines à 60 époques, une seule à 150. Les intervalles de l'AUROC ne reflètent que l'échantillon de test.
- Le jeu de test a déjà servi à évaluer deux modèles avant ces trois-là, et 60 époques ont été gardées en connaissant ces résultats : les chiffres peuvent être optimistes.
- 63 images positives au test : les chiffres par région sont très bruités. Les régions « hanche » et « épaule » sont presque absentes. Une image à plusieurs régions est comptée dans la première.
- Les images viennent de trois hôpitaux du Bangladesh. Rien ne dit que le modèle fonctionne sur d'autres appareils ou populations.
- Dans environ la moitié des images avec fracture, aucune fracture n'est localisée (IoU ≥ 0,5) : le bon AUROC image ne doit pas être lu comme une bonne localisation.
- Les images sans fracture ne sont pas des images « normales » au sens clinique : elles peuvent présenter d'autres lésions ou du matériel (plâtre, implants).

## Licences

Code de ce dépôt : MIT. Poids de `poids/` : AGPL-3.0 (ultralytics). Données FracAtlas : CC BY 4.0. La bibliothèque ultralytics (YOLOv8) est sous licence AGPL-3.0 : elle s'applique à ce qui l'utilise, à vérifier avant tout usage commercial.
