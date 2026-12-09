# Deployment and CI

## Docker

The included `Dockerfile` builds a single image that runs both the FastAPI backend and
the Streamlit UI under `supervisord`. This is the configuration used for deployment on
[HuggingFace Spaces](https://huggingface.co/spaces).

```bash
docker build -t blue-horizon .
docker run -p 7860:7860 \
  -e OPENAI_API_KEY=... \
  -e PGSQL_RW_DB_URL=... \
  -e PGSQL_RO_DB_URL=... \
  blue-horizon
```

The UI is served on port `7860`. The FastAPI backend runs internally on
`127.0.0.1:8000` and is not exposed outside the container.

The Space's own settings (title, SDK, `app_port`, startup timeout) live in
`deploy/hf_space_metadata.yml`, not in `README.md`. HuggingFace reads them from the
README's YAML front matter, so the deploy job prepends that file to `README.md` on the
commit it pushes to the Space. Edit the YAML file to change them; the GitHub README never
carries the block.

`deploy/.streamlit/config.toml` disables Streamlit's CORS check. The Space serves the
app through HuggingFace's own proxy, whose origin does not match the one Streamlit sees.
For a WebSocket, Streamlit's CORS check is a server-side test of the `Origin` header, so
with it off any page can open a session to the app. That session carries none of the
visitor's credentials: Streamlit's login cookie is `SameSite=Lax`, so the browser leaves
it off a handshake started from another site, and an anonymous session's id lives in the
URL rather than in a cookie. Such a page gets nothing a visitor opening the Space
directly would not.

XSRF protection is left at Streamlit's default. Streamlit turns it on whenever
`secrets.toml` has an `[auth]` section, which `deploy/generate_secrets.py` writes when
OAuth is configured, whatever the config file says. It guards file uploads and the
reading of the login cookie, and the app has no file uploader.

The config also turns off Streamlit's usage statistics, which visitors' browsers would
otherwise send to Streamlit; the [privacy policy](../privacy.md) says no trackers run.

Sign-in is optional, and the login page offers a button per configured provider. Google
is enabled by setting `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, and `COOKIE_SECRET` as
HuggingFace Space secrets. Hugging Face sign-in needs no secrets: `hf_oauth: true` in
`deploy/hf_space_metadata.yml` makes the platform register an OAuth app and inject
`OAUTH_CLIENT_ID` and `OAUTH_CLIENT_SECRET`. Both providers admit any account. The Google
OAuth app is published but unverified, so Google may show visitors an unverified app
warning. `deploy/generate_secrets.py` writes the project-level
`.streamlit/secrets.toml` that Streamlit's auth support expects from those environment
variables at container start, with one `[auth.<provider>]` section per provider.
The Hugging Face section also sets
`client_kwargs = { prompt = "consent", scope = "openid profile" }`. Streamlit
otherwise sends `prompt=select_account`, which Hugging Face rejects with
`invalid_request`. Streamlit logs that rejection and returns the visitor to the login
page, so from the browser it looks like the page just reloaded. The scope leaves out
`email`, which the app does not use, and must match the Space's OAuth scopes (the
default, `openid profile`), or Hugging Face rejects the login.

The container log is lost on every restart. To keep it, set `AXIOM_API_KEY` as a Space
secret and `AXIOM_DATASET` as a Space variable; both processes then ship their records
to that Axiom dataset. See [Architecture](../architecture/index.md#logging).

Both processes run as user `user` (uid 1000) rather than root. `data/` is excluded from
the image entirely, since resets are performed via Neon branches rather than by
reloading from source files.

## MCP server on Prefect Horizon

The [MCP server](../architecture/booking-agent.md#mcp-server) is deployed separately,
on [Prefect Horizon](https://horizon.prefect.io), which hosts personal FastMCP servers
for free. Horizon clones the whole repository, because the server imports
`blue_horizon`, but runs only the entrypoint:

```
mcp_server/mcp_booking.py:mcp
```

Horizon imports the `mcp` object and ignores the file's `if __name__ == "__main__"`
block, which exists only for local runs.

Horizon picks the build's Python version by walking up from the entrypoint's directory
and reading the first `.python-version` it finds, then `pyproject.toml`'s version
metadata, falling back to Python 3.12. The repository root's `.python-version` pins it
to 3.14, matching the Dockerfile and CI. Without that file Horizon would have to resolve
`requires-python`, and its documentation does not say how it treats a range.

Point Horizon's requirements setting at `mcp_server/requirements.txt`. Left to itself,
Horizon runs `uv sync` on `uv.lock`, which installs every project dependency, including
any package without a Python 3.14 wheel, and Horizon's image has no compiler, so such
a build fails. The requirements file is exported
from the `mcp` dependency group alone, which names `fastmcp` plus the project
dependencies the server imports. Importing `blue_horizon.agents.booking` also imports its
LangChain modules, so those are in the group even though the server never calls them.
`blue_horizon` itself is not installed; it is imported from the cloned repository.
Horizon does not put the repository root on `sys.path`, so `mcp_booking.py` adds it
before importing `blue_horizon`.
Horizon's build copies the repository through the root `.dockerignore`, so that file must
not exclude `mcp_server/`.

Set these environment variables on Horizon:

| Variable | Value |
|---|---|
| `PGSQL_RO_DB_URL` | The read-only (`bh_agent_ro`) URL |
| `PGSQL_RW_DB_URL` | The same read-only URL |
| `AXIOM_API_KEY`, `AXIOM_DATASET` | Optional, to ship logs as service `blue-horizon-mcp` |

`load_app_config()` requires `PGSQL_RW_DB_URL`, but the server does not use it. Giving it the read-only URL in place of the read-write one keeps every
credential that can write to the database off a third-party host.

To check the server loads before pushing, run `fastmcp inspect
mcp_server/mcp_booking.py:mcp` from the repository root. It imports the module, so it
runs the startup database reads and builds the tool schema.

## Continuous integration

[`.github/workflows/ci.yml`](https://github.com/iannellis/Blue-Horizon-AI-Concierge/blob/main/.github/workflows/ci.yml)
runs on every push to `main` that touches relevant paths. It is path-filtered, so an
eval-only change does not rebuild the container and a docs-only change runs nothing.

```
changes (detect changed paths)
   |
   +-- unit-tests ................ blue_horizon/, eval/, ui/, tests/ changed
   |
   +-- db-integration-tests ...... blue_horizon/, eval/, mcp_server/, tests/ changed
   |      resets the Development Neon branch, then runs -m db_integration
   |
   +-- eval ...................... eval/ or blue_horizon/ changed; needs: db-integration-tests
   |      resets the branch again, runs the smoke eval,
   |      then ci_check against the pinned baseline
   |
   +-- deploy .................... needs: all three above passed or skipped
          pushes an orphan commit to the HuggingFace Space
```

The `needs:` edge from `eval` to `db-integration-tests` exists for sequencing, not just
gating: both jobs reset and write to the same shared Development branch, and running
them concurrently would have each pull the rug out from under the other.

Every job tolerates its upstream being *skipped* as well as *succeeded*, so a change
that touches only `deploy/` still deploys without waiting on tests that had no reason to
run.

### A failure mode worth knowing about

`eval` runs only after `db-integration-tests` passes. When the DB tests fail, `eval`
shows as **skipped**, not failed. The deploy is still blocked, because the deploy gate
checks `db-integration-tests` directly. But the eval itself has not run, so a broken
eval stays hidden for as long as the DB tests stay red. That once hid a real eval crash
for several commits: the eval had not been passing, it had not been running at all.

If eval results stop appearing in CI, check whether `db-integration-tests` is red before
concluding the eval is fine.

### Other workflows

| Workflow | Trigger | Config | Baseline |
|---|---|---|---|
| `ci.yml` (smoke eval) | Push to `main` | `eval_config.toml`, `--dataset smoke` | `hotel_agent_eval_smoke_baseline.json` |
| `eval_full.yml` (full eval) | Manual | `eval_config.toml`, `--dataset full` | `hotel_agent_eval_full_baseline.json` |
| `stress.yml` | Manual | `stress_config.toml` | None |
| `docs.yml` | Push to `main` touching `docs/` or `mkdocs.yml` | None | None |

All evaluation workflows upload `eval/logs/` and `eval/outputs/` as downloadable
artifacts. The smoke eval blocks the deploy job on failure.

### Required secrets and variables

Secrets, set on the `CI` environment:

| Secret | Purpose |
|---|---|
| `LANGSMITH_API_KEY` | Dataset loading and tracing |
| `GEMINI_API_KEY` | Judge and Ragas metrics |
| `OPENAI_API_KEY` | Agents and embeddings |
| `NEON_API_KEY` | Branch reset |
| `PGSQL_RW_EVAL_DB_URL` | Development branch, read-write role |
| `PGSQL_RO_EVAL_DB_URL` | Development branch, read-only role |
| `PGSQL_ROOT_EVAL_DB_URL` | Development branch, schema owner. Optional; the one test needing it skips gracefully |
| `HF_TOKEN` | HuggingFace write token |

Variables: `LANGSMITH_TRACING`, `LANGCHAIN_PROJECT`, `HF_SPACE`.

## Updating the pinned requirements files

`deploy/requirements.txt` (the `ui` group, installed by the `Dockerfile`) and
`mcp_server/requirements.txt` (the `mcp` group alone, without the project's
dependencies, installed by Prefect Horizon) are generated from `uv.lock`. Do not edit
them by hand. CI needs no committed file: each workflow runs `uv export` for the `ui`,
`eval`, and `mcp` groups at install time (`mcp` lets the DB tests import the MCP server).
After changing dependencies in `pyproject.toml`, refresh the lock file and regenerate
both files:

```bash
uv lock
uv run python scripts/export_requirements.py
```

Commit the changed `uv.lock` and both `requirements.txt` files together. If the MCP
server starts importing a new package, add it to the `mcp` group.

Use the script rather than a bare `uv export`. `uv export` includes the project itself by
default, but the image copies only `blue_horizon/` and `ui/`, not `pyproject.toml` or the
build backend, so pip would be handed a package it cannot build and the image build would
fail. The script passes `--no-emit-project` to prevent that. To change which groups go
into which file, edit `REQUIREMENTS_TARGETS` in `scripts/export_requirements.py`.

## The documentation site

This site is built with [MkDocs](https://www.mkdocs.org/) and the
[Material](https://squidfunk.github.io/mkdocs-material/) theme, with
[mkdocstrings](https://mkdocstrings.github.io/) generating the
[Code Reference](../reference/index.md) from the project's Google-style docstrings.

Build and preview locally:

```bash
uv sync --group docs
uv run mkdocs serve
```

Then open `http://127.0.0.1:8000`.

`.github/workflows/docs.yml` builds the site and publishes it to GitHub Pages on every
push to `main` that touches `docs/`, `mkdocs.yml`, or the Python package. The Pages
source must be set to **GitHub Actions** in the repository settings.

mkdocstrings reads the source statically via [griffe](https://mkdocstrings.github.io/griffe/)
rather than importing it, so the docs build needs only MkDocs and its plugins installed,
not the project's runtime dependencies or any credentials.
