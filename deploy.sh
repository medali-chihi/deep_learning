#!/usr/bin/env sh
# Déploiement sur la machine cible (poste local ou serveur de l'université) à partir du bundle de release :
#   tar xzf projet7-deploiement-<version>.tar.gz && sh deploy.sh
# Récupère les images publiées par la CI (GitHub Container Registry) et (re)démarre la pile complète.
set -eu
ENV_FILE=${ENV_FILE:-deploy.env}
docker compose --env-file "$ENV_FILE" pull api monitor ui register
docker compose --env-file "$ENV_FILE" up -d --no-build
echo "Interface : http://localhost:8501 | API : http://localhost:8000/docs | Grafana : http://localhost:3000"
