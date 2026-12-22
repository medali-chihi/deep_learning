# T6 — Paquet d'inférence (partie A)

- Modèle ONNX : 0.619 Mo ; repli météo seule : graine 42.
- Non-régression ONNX Runtime vs PyTorch : écart max des logits 2.86e-06 (tolérance 1e-04).
- Version des données (dvc.lock) : {'data/processed/samples': '0681bf0518628cac7597a43f00afc34c.dir', 'data/processed/splits': '187e3572d4e65c2c2c24f70a29d84521.dir'}

## Seuils par mode (choisis sur la validation : rappel ≥ cible)

| mode        |   température |   seuil |   val AUC-PR |   val rappel |   test AUC-PR |   test rappel |   test précision |   test F1 |
|:------------|--------------:|--------:|-------------:|-------------:|--------------:|--------------:|-----------------:|----------:|
| fusion      |        2.1051 |  0.3302 |        0.906 |        0.821 |         0.828 |         0.75  |            0.857 |     0.8   |
| image_seule |        2.0318 |  0.6813 |        0.773 |        0.821 |         0.666 |         0.875 |            0.424 |     0.571 |
| meteo_seule |        2.5071 |  0.7154 |        0.817 |        0.821 |         0.795 |         0.312 |            1     |     0.476 |

Seuil T5 (F1 max, 0,954) appliqué au test : rappel 0.00, précision 0.00 (0 vrais positifs sur 16).
