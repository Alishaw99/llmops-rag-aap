#!/bin/bash
set -euo pipefail
cd /opt/campusx-rag
docker compose --env-file images.env exec -T frontend python - <<'PY'
from urllib.request import urlopen
for url in ("http://api:8000/health", "http://localhost:8501/_stcore/health"):
    with urlopen(url, timeout=10) as response:
        if response.status != 200:
            raise SystemExit(f"Failed health check: {url}")
PY
