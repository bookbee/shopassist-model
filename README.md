# shopassist-model

Runs the LLMs and embedding model that `shopassist` needs, as an Ollama
server in Docker — so nobody on the team has to install Ollama and pull
multi-gigabyte models by hand, and so the model choice can be swapped
without touching `shopassist`'s code, just its `.env`.

Everything here is sized for a capstone laptop by default. Where that
matters for a real production deployment instead, it's called out —
this isn't a toy that needs rewriting later, just a small default that
needs a bigger config.

## What this actually is

- The official `ollama/ollama` Docker image, running the Ollama server —
  this project doesn't build a custom model runtime, it configures and
  bootstraps the standard one.
- A one-shot `model-bootstrap` job (a small Python script in a container)
  that pulls whatever models are listed in `config/models.yaml` into the
  `ollama` service on startup.
- A few placeholders — `models/Modelfile.*` and
  `scripts/optimize_model.py` — for tuning that isn't needed yet at
  capstone scale but will be worth doing before real production traffic.
  They're stubs on purpose; see **Model optimization placeholders** below.

## Prerequisites

- Docker Desktop (or Docker Engine + Compose v2 plugin on Linux)
- ~4GB free disk for the default models; more if you point
  `config/models.yaml` at something bigger
- No GPU required for the capstone default — see **Choosing a model**

## Quick start

```bash
cp .env.example .env
docker compose up -d
```

That starts `ollama` and runs `model-bootstrap` once to pull the
configured models — the first run takes a few minutes (downloading ~2GB);
after that, restarts are fast because the models persist in a named
Docker volume, not inside the container.

Watch it work:

```bash
docker compose logs -f model-bootstrap
```

Verify everything's actually up and answering:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r scripts/requirements.txt
python scripts/healthcheck.py
```

Or skip the local venv and just curl it directly:

```bash
curl http://localhost:11434/api/tags
```

## Choosing a model

`config/models.yaml` maps roles to Ollama model tags — one entry per
`OLLAMA_*_MODEL` env var that `shopassist` reads:

```yaml
router: &default_chat_model llama3.2:3b-instruct
agent_reason: *default_chat_model
agent_interpret: *default_chat_model
generative: *default_chat_model
embedding: nomic-embed-text
```

The default is `llama3.2:3b-instruct` (~2GB, runs fine on CPU) —
`shopassist`'s own code actually defaults its env vars to the much
heavier `llama3:8b-instruct` (~4.7GB, noticeably slower without a GPU).
Pick one:

- **Keep this project's lighter default** (recommended for a laptop):
  after `docker compose up -d`, update `shopassist`'s `.env` to match —
  ```env
  OLLAMA_ROUTER_MODEL=llama3.2:3b-instruct
  OLLAMA_AGENT_REASON_MODEL=llama3.2:3b-instruct
  OLLAMA_AGENT_INTERPRET_MODEL=llama3.2:3b-instruct
  OLLAMA_GENERATIVE_MODEL=llama3.2:3b-instruct
  ```
- **Match shopassist's current default instead:** change every value in
  `config/models.yaml` to `llama3:8b-instruct`, re-run
  `docker compose up model-bootstrap`, and budget for a slower pull and
  slower CPU inference (or bump `OLLAMA_MEMORY_LIMIT` in `.env` and give
  it a GPU — see **Scaling to production**).

Either way, `nomic-embed-text` for `embedding` is small (~274MB) and fine
on any hardware — no reason to change it unless you need multilingual
embeddings or a different vector dimension.

## Connecting shopassist to this service

If `shopassist` runs on the host (not in Docker), it's already pointed at
the right place — its own `.env.example` defaults `OLLAMA_API_BASE_URL` to
`http://localhost:11434`, which is exactly where this compose file
publishes the port.

If `shopassist` is ever containerized too, put both compose files on the
same Docker network instead of going through the host's published port:
add this project's network as external in `shopassist`'s compose file —

```yaml
networks:
  shopassist-model-network:
    external: true
```

— and set `OLLAMA_API_BASE_URL=http://shopassist-ollama:11434` there
(container-to-container, by service name, no port publishing needed).

## Model optimization placeholders

`scripts/optimize_model.py` has three functions, all `raise
NotImplementedError` on purpose:

- `build_custom_model` — bake a `models/Modelfile.<role>` (system prompt,
  sampling parameters) into a stable named model via `ollama create`, so
  `shopassist` can point at e.g. `shopassist-generative` instead of a raw
  upstream tag.
- `quantize_model` — trade precision for memory/speed once there's a
  specific hardware target to tune for.
- `benchmark_model` — measure latency/tokens-per-second so a change to
  either of the above is justified by a number, not a guess.

None of this runs today. The `models/Modelfile.*` files are usable right
now if you want to try one by hand (`ollama create shopassist-router -f
models/Modelfile.router`), but `model-bootstrap` doesn't build them
automatically — the capstone deployment intentionally runs the base
models unmodified. Wire these up when there's an actual latency
complaint, memory budget, or quality regression to respond to.

## Scaling to production

What changes, roughly in order of how much it costs to do:

1. **Bigger model** — edit `config/models.yaml`, re-run
   `docker compose up model-bootstrap`, update `shopassist`'s
   `OLLAMA_*_MODEL` vars to match. No other code changes.
2. **More memory** — raise `OLLAMA_MEMORY_LIMIT` in `.env`.
3. **GPU acceleration** — install the NVIDIA Container Toolkit on the
   host, uncomment the `deploy.resources.reservations.devices` block in
   `docker-compose.yml` under the `ollama` service.
4. **Pin the image** — set `OLLAMA_IMAGE_TAG` to a specific released
   version instead of `latest`, so a production deploy doesn't silently
   pick up an upstream change.
5. **Off this box entirely** — at real scale, a single Ollama container
   is still one process on one machine. At that point look at either a
   managed inference endpoint or a proper multi-GPU serving setup
   (vLLM, TGI) instead of scaling this compose file further — this
   project is deliberately the "one box, one process" version.

## Troubleshooting

- **`model-bootstrap` exits immediately, `ollama` never goes healthy** —
  check `docker compose logs ollama`; usually a port conflict
  (`OLLAMA_PORT` already in use) or not enough memory for
  `OLLAMA_MEMORY_LIMIT`.
- **First pull is slow / seems stuck** — it isn't; `docker compose logs
  -f model-bootstrap` streams real progress percentages. A 2GB model over
  a slow connection can genuinely take several minutes.
- **`healthcheck.py` says a model isn't installed yet** — bootstrap may
  still be running; check `docker compose ps` and the logs above before
  assuming something's broken.
- **Killed / OOM during inference** — `OLLAMA_MEMORY_LIMIT` is too tight
  for the model in `config/models.yaml`; raise it or pick a smaller model.

## Project structure

```
shopassist-model/
├── docker-compose.yml       ollama service + one-shot model-bootstrap job
├── .env.example             container-level config (ports, memory, image tag)
├── config/
│   └── models.yaml          role -> Ollama model tag, read by scripts/bootstrap.py
├── models/
│   ├── Modelfile.router      placeholder — parameter tuning, not built by default
│   ├── Modelfile.generative  placeholder — system prompt + parameters
│   └── Modelfile.embedding   placeholder — named alias for the embedding model
└── scripts/
    ├── Dockerfile             the model-bootstrap job's image
    ├── requirements.txt
    ├── bootstrap.py           pulls config/models.yaml's models on startup
    ├── healthcheck.py         smoke test: server + chat model + embedding model
    └── optimize_model.py      placeholders for quantization/benchmarking later
```
