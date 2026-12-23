# Scénario de dérive rejoué contre la pile Docker

Pile lancée par `docker compose up -d --build` (7 services), puis flux envoyé à l'API conteneurisée :

    python -m src.monitoring.scenario --url http://localhost:8000

Fichiers copiés depuis le volume du service `monitor` (`/data/reports`) :

- `periodes.csv` : statistiques de dérive et performance par période de 40 prédictions, calculées par le service ;
- `latest.json` : dernière période publiée dans Prometheus, avec les seuils ;
- `derive.png` : graphique produit par le service ;
- `scenario/flux_client.csv` : côté client, chaque requête envoyée (période, facteur d'assombrissement, label différé, réponse de l'API).

Capture du tableau Grafana correspondant : `reports/final/figures/grafana.png` (figure 20 du rapport final).
