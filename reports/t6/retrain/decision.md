# T6 — Réentraînement (challenger contre champion)

Critères (déclarés avant l'expérience) : gain ≥ 0.02 d'AUC-PR sur la validation assombrie (facteur 0.6) et perte ≤ 0.02 sur la validation d'origine. Le test est rapporté pour information.

|            |   val_origine |   val_assombrie |   test_origine |   test_assombri |
|:-----------|--------------:|----------------:|---------------:|----------------:|
| champion   |         0.906 |           0.899 |          0.828 |           0.835 |
| challenger |         0.88  |           0.872 |          0.849 |           0.831 |

Gain sur la référence dérivée : -0.028 ; perte sur la référence d'origine : +0.026 -> **pas de promotion**.

Registre : {"name": "projet7-stress-hydrique", "version": "5", "alias": "challenger", "run_id": "e81b07703a784b6caf3fb8cb30583e9f"}