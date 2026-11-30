FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends git make ca-certificates nodejs \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-cache-dir uv==0.10.6 \
    && useradd --create-home --shell /bin/bash dev

ENV UV_LINK_MODE=copy

WORKDIR /workspaces/590_agents
COPY --chown=dev:dev pyproject.toml uv.lock README.md AGENTS.md Makefile .gitignore .env.example ./
COPY --chown=dev:dev src/ ./src/
COPY --chown=dev:dev tests/ ./tests/
RUN chown -R dev:dev /workspaces/590_agents

USER dev
# A local snapshot baseline makes agent edits reviewable without host Git access.
RUN git init -b bootstrap \
    && git add . \
    && git -c user.name="Bootstrap Snapshot" -c user.email="bootstrap@example.test" \
       commit -m "Initial isolated source snapshot" \
    && uv sync --locked
