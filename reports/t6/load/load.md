# T6 — Test de charge (POST /predict, image + météo)

| Clients simultanés | Requêtes | Erreurs | Débit (req/s) | Latence client p50 / p95 (ms) | Latence serveur p50 / p95 (ms) |
|---|---|---|---|---|---|
| 1 | 300 | 0 | 23.6 | 39.2 / 59.0 | 30.0 / 32.5 |
| 4 | 300 | 0 | 28.2 | 139.5 / 152.4 | 29.2 / 32.3 |
| 8 | 300 | 0 | 28.4 | 281.4 / 299.8 | 29.5 / 32.4 |
