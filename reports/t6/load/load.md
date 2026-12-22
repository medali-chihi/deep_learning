# T6 — Test de charge (POST /predict, image + météo)

| Clients simultanés | Requêtes | Erreurs | Débit (req/s) | Latence client p50 / p95 (ms) | Latence serveur p50 / p95 (ms) |
|---|---|---|---|---|---|
| 1 | 300 | 0 | 23.5 | 38.9 / 60.1 | 29.3 / 32.2 |
| 4 | 300 | 0 | 29.1 | 135.2 / 145.9 | 28.5 / 31.9 |
| 8 | 300 | 0 | 29.1 | 272.6 / 306.3 | 28.7 / 31.9 |
