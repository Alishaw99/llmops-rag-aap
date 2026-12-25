#!/bin/bash
set -euo pipefail
cd /opt/campusx-rag
registry=$(sed -n 's/^REGISTRY=//p' images.env)
region=$(sed -n 's/^AWS_REGION=//p' images.env)
aws ecr get-login-password --region "$region" | docker login --username AWS --password-stdin "$registry"
docker compose --env-file images.env pull
docker compose --env-file images.env up -d --wait --wait-timeout 600
