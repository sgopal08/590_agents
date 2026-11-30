# 590 agents

Standalone Python 3.12 CLI agents for COMP 590. Each implementation lives in its
own package under `src/agents590/`; all share one CLI and typed interface. This
project owns model configuration and agent logic. The sibling `evals/` project
owns Harbor tasks and adapters. Harbor is not a dependency of this package.

## Setup and usage

```sh
uv sync --locked
uv run agents590 --list
uv run agents590 krisj_echo -i "Hello from the CLI"
uv run python -m agents590 krisj_echo --instruction "The same shared entry point"
```

`-i` / `--instruction` passes one instruction. `--cwd` selects an existing working
directory, `--model` overrides the agent's model, and `--env-file` explicitly loads
configuration without overriding variables already exported in the shell.

The `krisj_echo` agent returns the instruction without tools or API requests. The
`krisj_starter` agent is the migrated course scaffold: its model/tool loop intentionally
raises `NotImplementedError` until implemented. Its settings already support
per-run model overrides through `RunContext.model`.

For use outside this checkout:

```sh
uv tool install --editable /absolute/path/to/590_agents
agents590 krisj_echo -i "An instruction from another project"
```

Changes to implementation source are picked up by new invocations. Reinstall or
run `uv sync` after changing entry-point registrations in `pyproject.toml`.

## Add an agent

1. Create a package such as `src/agents590/my_agent/`.
2. Implement a no-argument class with `async run(instruction: str, context:
   RunContext) -> str`. Honor `context.cwd` when executing tools and use
   `context.model` for the explicit model override.
3. Register `my-agent = "agents590.my_agent:MyAgent"` under
   `[project.entry-points."agents590.agents"]`, then run `uv sync`.
4. Add pytest tests and run `make check` and `make test`.

`agents590 my-agent -i "..."` and `python -m agents590 my-agent -i "..."`
then use the same implementation. Entry points also allow separately installed
packages to register additional agents. Duplicate names produce an error.

## UNC Azure configuration

```sh
cp .env.example .env
# Fill in your UNC subscription key and an enabled deployment alias.
uv run agents590 krisj_starter --env-file .env --model openai/YOUR_DEPLOYMENT -i "..."
```

The coding loop remains a scaffold. To explicitly make one billable connectivity
request through the migrated smoke command, run `make smoke`.

| Setting | Azure alias (takes precedence) | Meaning |
| --- | --- | --- |
| `OPENAI_API_KEY` | `AZURE_OPENAI_API_KEY` | UNC subscription key |
| `OPENAI_MODEL` | `AZURE_OPENAI_DEPLOYMENT` | Default deployment alias |
| `OPENAI_ENDPOINT` | `AZURE_OPENAI_ENDPOINT` | HTTPS origin; defaults to `https://azureaiapi.cloud.unc.edu` |

The explicit `--model` wins over environment defaults. The provider removes an
optional `openai/` prefix, preserves the deployment alias, and sends standard
OpenAI SDK requests to the UNC `/openai/v1/` gateway with bearer authentication.
Requests use `store=False` and `background=False`. Blank explicit settings fail;
public OpenAI endpoints are rejected. `OPENAI_BASE_URL` is ignored because the
client sets its base URL explicitly. Keep `.env` private; it is excluded from
Git and built wheels.

This configuration was migrated from `evals/src/coding_agent/provider.py`, whose
UNC routing was checked against LearnWithAI revision
`5c239db1b27abdb28c1969fbb1046ee0d700ea53`. Tests use mocked HTTP transports.

## Development

```sh
make check  # Ruff lint/format and Pyright static type checking
make test   # pytest, with no live model requests
```

VS Code recommends Python, Pylance, and Ruff. Pylance and the Pyright CLI share
the strict `[tool.pyright]` configuration in `pyproject.toml`; VS Code uses
`.venv/bin/python`. Python source is annotated and the distribution includes
`py.typed`. `make clean` removes generated caches and build output while keeping
the virtual environment and `.env`.

## Evaluate through Harbor

The sibling `evals/` repository supplies the generic installed-agent adapter:

```sh
cd ../evals
make agent AGENT=krisj_echo
make agent AGENT=my-agent MODEL=openai/YOUR_DEPLOYMENT ENV_FILE=../590_agents/.env
```

The second command requires that agent to be registered and implemented and may
make billable model requests. The adapter uploads a source snapshot containing
the package metadata, README, and `src/`, installs its locked runtime dependencies in an isolated sandbox
virtual environment, and invokes `python -m agents590 <agent> -i <instruction>`.
Credentials are read from the explicit environment file on the host and passed
as process environment values; the file itself is not uploaded. New agents need
no new Harbor adapter.

## Project skills for sgopal_agent

Put project skills in `<working directory>/skills/<name>/SKILL.md`, with YAML
frontmatter containing nonempty `name` and `description` strings. At startup,
`sgopal_agent` includes those fields and each relative path in its skill catalog.
The model uses `read_file` to load relevant instructions and referenced files
only when needed. Skills do not override the user's request.

Discovery checks only immediate skill folders under `skills/`. Missing,
unreadable, malformed, or out-of-workspace skill files are skipped. No global
installation directory or new tool is required.

## Bootstrap sgopal_agent in a devcontainer

Open this `590_agents` folder in VS Code with Docker running and the Dev
Containers extension installed. Choose **Dev Containers: Reopen in Container**.
The first startup runs `make check` and `make test`; no model calls are made.

This workspace uses a named Docker volume instead of mounting your host source.
On first creation, Docker seeds it from the image's snapshot of your current
`src/`, tests, and project configuration, including uncommitted source changes.
The host `.git`, `.env`, virtual environment, and Docker socket are not mounted
by this configuration. A new local Git repository on branch `bootstrap` contains
an initial snapshot commit so you can review edits with `git diff`.

In the container terminal, start with API-free checks:

```sh
uv run --locked agents590 --list
make check
make test
```

To run your agent, create a separate credential file inside the container:

```sh
cp .env.example /home/dev/agent.env
chmod 600 /home/dev/agent.env
```

Open `/home/dev/agent.env` in the container's editor and enter your existing
subscription key, deployment alias, and endpoint. This file is outside the
workspace and is not committed or baked into the image. It may need to be
recreated after a rebuild. Do not put credentials in the instruction or commands.

Then try one small development task (this makes billable model requests):

```sh
uv run --locked agents590 sgopal_agent --cwd /workspaces/590_agents \
  --env-file /home/dev/agent.env \
  -i "Read AGENTS.md. Add a pytest test for reading a missing file. Run make check and make test, then summarize your changes. Do not commit."
```

Review `git diff`, run `make check` and `make test` yourself, and keep only changes
you understand. Each new invocation loads the edited source. Skills placed in
this workspace's `skills/<name>/SKILL.md` are discovered normally.

Edits persist in the Docker volume and do not update the host checkout. Rebuilding
the image does not overwrite an existing volume with newer host source. Use
**File: Save As** from the container editor to copy reviewed files to your host,
or export a patch for review. A fresh volume is needed to seed a fresh snapshot;
keep any work you want before removing a volume. The container has network access
for dependencies and model requests; it is development isolation, not a security
boundary against hostile code. No live self-editing run is started automatically.
