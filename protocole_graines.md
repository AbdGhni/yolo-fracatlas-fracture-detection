# Réentraînement sur trois graines, fixé avant de lancer

## Pourquoi
Les poids et les prédictions par image des premiers entraînements n'ont pas été conservés. Le README signalait aussi que la variabilité entre exécutions n'était pas mesurée. On répond aux deux.

## Ce qui est fait
Trois entraînements avec les réglages déjà publiés du modèle de référence (YOLOv8s, 60 époques, patience 20, 640 px, lot de 16), graines 0, 1 et 2. Mêmes données et même découpage, moins deux doublons : IMG0003375 et IMG0003376, qui montrent une fracture et sont dans le test, étaient aussi présentes étiquetées « sans fracture » dans l'entraînement et la validation. Ces copies sont retirées (2 686 / 383 / 295 images sans fracture). Le défaut vient du jeu d'origine et touchait les résultats publiés avant. Le seuil de chaque modèle est choisi sur la validation par l'indice de Youden, puis appliqué au test.

La graine 0 reprend les réglages du premier entraînement ; elle ne redonnera pas les mêmes chiffres au bit près (calcul sur carte graphique, versions des bibliothèques).

## Ce qui sera rapporté
Pour chaque graine, puis en moyenne, minimum et maximum : AUROC par image, sensibilité, spécificité, part des images avec fracture où au moins une fracture est localisée (IoU ≥ 0,5), mAP50, fausses boîtes par image sans fracture. Les trois sont publiées, quel que soit le résultat. Le jeu de test a déjà servi à évaluer deux modèles, et le choix de garder 60 époques a été fait en connaissant ces résultats. Les chiffres peuvent donc être optimistes ; aucun nouveau réglage n'est choisi ici.

L'étendue entre graines sera comparée à l'écart de 6 points d'AUROC observé auparavant entre 60 et 150 époques. Lecture descriptive : trois graines ne permettent pas de test, et l'étendue à 60 époques ne dit rien de la variabilité à 150.

## Cas montrés dans le portfolio
Modèle : graine 0, quel que soit son résultat. Le score d'une image est la confiance de sa boîte la plus sûre ; une boîte est retenue si sa confiance atteint le seuil choisi sur la validation. Les images de test sont rangées en quatre groupes :
1. fracture localisée : au moins une boîte retenue avec IoU ≥ 0,5 ;
2. fracture signalée au mauvais endroit : au moins une boîte retenue, aucune avec IoU ≥ 0,5 ;
3. fracture manquée : aucune boîte retenue ;
4. fausse alerte : image sans fracture, au moins une boîte retenue.

Dans chaque groupe, l'image montrée est celle dont le score est médian (rang (n − 1) // 2 par score croissant, puis par nom de fichier). La taille de chaque groupe est affichée à côté, ainsi que le nombre d'images sans fracture et sans alerte. Un groupe vide est signalé comme tel. Une image n'est écartée que si elle contient un texte identifiant ; on prend alors la suivante et on l'écrit.
