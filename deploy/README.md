# CI and EC2 deployment

CI checks pushes to `main` that change `param.yaml`. Development mode runs
offline tests and collects the live gates. A push with `evaluation.mode: full`
or a manual CI run on main with **full** checked spends model credits, updates
MLflow, and starts CD if promotion succeeds. Manual runs default to checks only.
The CI runner builds the evaluation index from the committed processed text on
first use. Keep one champion with matching metrics and the same benchmark in
the DagsHub `rag-app` experiment before enabling promotion.

## GitHub settings

Configure secrets `OPENAI_API_KEY`, `DAGSHUB_USER_TOKEN`, `LANGFUSE_PUBLIC_KEY`,
`LANGFUSE_SECRET_KEY`, `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`.
Set the variable `LANGFUSE_BASE_URL` to your Langfuse endpoint.
Check the region, repositories, bucket, application and deployment group in
`.github/workflows/cd.yaml`. The AWS identity needs ECR push and repository
access, S3 upload, and CodeDeploy create and read permissions. Provision the
bucket, application and deployment group separately.

## Linux EC2 host

Install the CodeDeploy agent, AWS CLI, Docker Engine and Compose v2 with
`up --wait`. Grant the instance role S3 revision read and ECR pull access.
Provide the following root-only files on the host outside the revision.

- `/etc/campusx-rag/api.env` with `OPENAI_API_KEY`, `ADMIN_API_KEY`,
  `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL`.
- `/etc/campusx-rag/frontend.env` with `OPENAI_API_KEY` for session titles.

Use one KEY=value per line. Do not commit these files. The API stays on the
Compose network. Streamlit binds to 127.0.0.1:8501 for a local reverse proxy
or SSH tunnel. Use authenticated access since the frontend shares session
storage. The first startup per revision embeds processed transcripts and incurs
OpenAI charges. Sessions persist across revisions. Each revision uses its own
index volume, so plan disk space and cleanup after the rollback window.

CD waits for service health and the CodeDeploy deployment result. Configure
rollback in the deployment group. A deployment failure does not reverse an
already completed MLflow promotion.
