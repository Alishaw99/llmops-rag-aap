#!/bin/sh
set -eu
python - <<'PY'
from app.vector_store import chunk_size, chunk_overlap, upsert_documents, vs
stats = upsert_documents(chunk_size, chunk_overlap)
if stats["skipped_files"] or not vs.get(limit=1, include=[])["ids"]:
    raise SystemExit("Incomplete API transcript index")
PY
exec uvicorn api.main:app --host 0.0.0.0 --port 8000
