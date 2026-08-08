# shopassist-model

> **New here, or just want to see it run?** Don't start with this repo.
> Clone all five ShopAssist repos as siblings and run
> [`shopassist-devops`](../shopassist-devops/) — one command brings up the
> whole platform, with **Docker Desktop as the only thing you install**.
> That README also has a plain-language tour of the architecture and a
> [concepts + further-reading guide](../shopassist-devops/README.md#concepts-and-where-to-read-more)
> for every AI term used across these projects.
>
> Read on here for how models are served and swapped, and how to run this service standalone.

A general-purpose, Docker-based platform for self-hosting generative and
classification models offline — so nobody on a team has to install
anything by hand, and models can be swapped by editing config here, not
application code. `shopassist` is this project's current consumer, not
the reason it exists: nothing in its serving code assumes ShopAssist.

Two model families, two serving paths, one project — each family gets its
own self-contained folder with the same shape (a `Dockerfile`, a bootstrap
job, an optimization placeholder):

- **`generative/`** — decoder-family (chat + embeddings), served by an
  Ollama server today. Named by role, not by engine — see **Reference
  architecture: vLLM** below for the production-scale alternative this
  folder is deliberately not locked to.
- **`classifier/`** — encoder-family (BERT-style classification:
  sentiment, review/feedback topic tagging), served by a small FastAPI app.

See **Encoder models** below for why these need two separate serving
paths rather than one.

Everything here is sized for a capstone laptop by default. Where that
matters for a real production deployment instead, it's called out —
this isn't a toy that needs rewriting later, just a small default that
needs a bigger config.

## What this actually is

- The official `ollama/ollama` Docker image, running the Ollama server —
  this project doesn't build a custom model runtime, it configures and
  bootstraps the standard one.
- A one-shot `ollama-bootstrap` job (a small Python script in a container,
  `generative/bootstrap.py`) that pulls whatever models are listed in
  `config/generative.yaml` into the `ollama` service on startup.
- A small FastAPI service (`classifier/app.py`) wrapping Hugging Face
  `transformers` pipelines for sentiment and zero-shot topic
  classification, plus its own one-shot `classifier-bootstrap` download
  job (`classifier/bootstrap.py`) — the encoder-model equivalent of the
  two bullets above; see **Encoder models** below.
- A few placeholders — `generative/Modelfile.*`, `generative/optimize.py`,
  and `classifier/optimize.py` — for tuning that isn't needed yet at
  capstone scale but will be worth doing before real production traffic.
  They're stubs on purpose; see **Model optimization placeholders** below.
- A **reference architecture**, not a running service by default —
  `vllm/docker-compose.vllm.yml` — for the production-scale generative
  engine this project's role-based naming is deliberately left open to.
  See **Reference architecture: vLLM** below.

## Prerequisites

- Docker Desktop (or Docker Engine + Compose v2 plugin on Linux)
- ~5.5GB free disk for the default models (~4GB decoder + embedding models,
  ~1.2GB encoder models); more if you point `config/generative.yaml` at
  something bigger
- No GPU required for the capstone default — see **Choosing a chat model**

## Quick start

A working `.env` already exists for local/capstone use. For any other
environment, create one in the repo root with:

```env
OLLAMA_IMAGE_TAG=latest
OLLAMA_PORT=11434
OLLAMA_MEMORY_LIMIT=6g
CLASSIFIER_PORT=8100
CLASSIFIER_MEMORY_LIMIT=4g
```

```bash
docker compose up -d
```

That starts `ollama` and runs `ollama-bootstrap` once to pull the
configured chat/embedding models, and `classifier-bootstrap` once to
download the configured classification models — first run takes a few
minutes (downloading ~3.2GB total); after that, restarts are fast because
everything persists in named Docker volumes, not inside any container.

Watch it work:

```bash
docker compose logs -f ollama-bootstrap        # chat/embedding model download
docker compose logs -f classifier-bootstrap    # classification model download
```

Verify the chat/embedding side is actually up and answering:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r generative/requirements.txt
python generative/healthcheck.py
```

Or skip the local venv and just curl it directly:

```bash
curl http://localhost:11434/api/tags
```

Verify the classification side:

```bash
curl -X POST http://localhost:8100/v1/classify/sentiment \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is absolutely amazing, best purchase ever!"}'
```

## Choosing a chat model

`config/generative.yaml` maps roles to Ollama model tags. The role names
below (`router`, `agent_reason`, ...) aren't a generic convention — they're
this project's current example, mirroring `shopassist`'s specific agent
architecture 1:1 with its `OLLAMA_*_MODEL` env vars. A different
consuming project would define its own role set here to match its own
architecture; nothing in `generative/` or `docker-compose.yml` assumes
these specific names.

```yaml
router: &default_chat_model llama3.2:3b
agent_reason: *default_chat_model
agent_interpret: *default_chat_model
generative: *default_chat_model
embedding: nomic-embed-text
```

The default is `llama3.2:3b` (~2GB, runs fine on CPU), and it already
matches what every other project asks for — `shopassist-service`'s own
`.env.example` and `docker-compose.yml`, and `shopassist-devops`'s
`SHOPASSIST_MODEL`. Nothing to reconcile out of the box.

**If you change it**, change it in both places or every LLM call fails
against a model that was never pulled:

1. this file (`config/generative.yaml`) — decides what actually gets
   pulled, then re-run `docker compose up ollama-bootstrap`;
2. `SHOPASSIST_MODEL` in `shopassist-devops/.env` — decides what
   `shopassist-service` asks for.

**Check the tag exists first.** Ollama tags are not guessable —
`llama3.2:3b-instruct` and `llama3:8b-instruct` both look plausible and
both 404, which surfaces only as a failed bootstrap job:

```bash
curl -so /dev/null -w '%{http_code}\n' \
  https://registry.ollama.ai/v2/library/llama3.2/manifests/3b    # 200 = real
```

Or just browse [ollama.com/library](https://ollama.com/library).

Stepping up to a bigger model (e.g. `llama3.1:8b`, ~4.7GB) means a slower
pull and noticeably slower CPU inference — bump `OLLAMA_MEMORY_LIMIT` in
`.env` and ideally give it a GPU first (see **Scaling to production**).

Either way, `nomic-embed-text` for `embedding` is small (~274MB) and fine
on any hardware — no reason to change it unless you need multilingual
embeddings or a different vector dimension.

## Encoder models: sentiment & topic classification

Ollama serves **decoder**-family models: GGUF checkpoints loaded by
llama.cpp for autoregressive text generation. Sentiment analysis and
review/feedback classification are better solved by **encoder**-family
models (BERT-style — a full pass over the input, not token-by-token
generation) — but Ollama has no path to load an arbitrary Hugging Face
`AutoModelForSequenceClassification` checkpoint. That's a real
architectural constraint, not a configuration gap: llama.cpp's GGUF format
and HF's `transformers` checkpoint format aren't interchangeable. So this
project runs a second, purpose-built serving path for these models,
alongside Ollama rather than instead of it — the same "official tool, thin
config/bootstrap layer around it" philosophy as the `ollama` service
above, just with `transformers.pipeline` as the official tool instead of
`ollama serve`.

`config/classifiers.yaml` maps two tasks to Hugging Face model repos:

```yaml
sentiment: nlptown/bert-base-multilingual-uncased-sentiment
feedback_topic: MoritzLaurer/deberta-v3-base-zeroshot-v2.0
```

- **`sentiment`** — BERT-base, fine-tuned to predict a 1-5 star rating.
  `classifier/app.py` buckets that into negative/neutral/positive
  (1-2/3/4-5 stars) so callers get a simple 3-way label, plus the raw star
  count and the model's confidence score.
- **`feedback_topic`** — DeBERTa-v3-base, fine-tuned for zero-shot (NLI)
  classification. This single model covers both "review classification"
  and "feedback analysis" — they're the same capability (classify text
  against a set of candidate labels) applied to different text with
  different labels, not two separate models. Zero-shot is the only
  workable "general-purpose" choice here: there's no labeled training data
  anywhere in this project family to fine-tune a fixed-label classifier
  on. Default candidate labels (`shipping`, `product quality`, `sizing`,
  `pricing`, `customer service`) live in `config/classifiers.yaml`; callers
  can supply their own label set per request instead.

Both are general-purpose, off-the-shelf checkpoints — used as-is, not
fine-tuned on ShopAssist's own data.

### Running it

Included in this project's own `docker compose up -d` — no separate step.
`classifier-bootstrap` downloads both models (~1.2GB combined) into the
`shopassist-classifier-models` volume, then `classifier` serves them:

```bash
curl -X POST http://localhost:8100/v1/classify/sentiment \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is absolutely amazing, best purchase ever!"}'

curl -X POST http://localhost:8100/v1/classify/feedback \
  -H "Content-Type: application/json" \
  -d '{"text": "The shipping took forever and the box arrived damaged."}'
```

`shopassist`'s `services/classifier_client.py` calls these same two
endpoints from `DataIngestionPipeline.ingest_product_catalog` — see that
repo's README for the consumer side.

`classifier` also exposes `GET /metrics` (via
`prometheus-fastapi-instrumentator`) — request count/latency by
route/status, scraped by shopassist-devops's optional observability
overlay.

## Connecting shopassist to this service

If `shopassist` runs on the host (not in Docker), it's already pointed at
the right place by default — `OLLAMA_API_BASE_URL` defaults to
`http://localhost:11434` in `services/llm_inference.py`, and
`CLASSIFIER_API_BASE_URL` defaults to `http://localhost:8100` in
`services/classifier_client.py` — exactly where this compose file
publishes each port.

If `shopassist` is ever containerized too, put both compose files on the
same Docker network instead of going through the host's published ports:
add this project's network as external in `shopassist`'s compose file —

```yaml
networks:
  shopassist-model-network:
    external: true
```

— and set `OLLAMA_API_BASE_URL=http://shopassist-ollama:11434` and
`CLASSIFIER_API_BASE_URL=http://shopassist-classifier:8000` there
(container-to-container, by service name, no port publishing needed).

## Model optimization placeholders

`generative/optimize.py` has three functions, all `raise
NotImplementedError` on purpose:

- `build_custom_model` — bake a `generative/Modelfile.<role>` (system
  prompt, sampling parameters) into a stable named model via `ollama
  create`, so `shopassist` can point at e.g. `shopassist-generative`
  instead of a raw upstream tag.
- `quantize_model` — trade precision for memory/speed once there's a
  specific hardware target to tune for.
- `benchmark_model` — measure latency/tokens-per-second so a change to
  either of the above is justified by a number, not a guess.

None of this runs today. The `generative/Modelfile.*` files are usable
right now if you want to try one by hand (`ollama create shopassist-router
-f generative/Modelfile.router`), but `ollama-bootstrap` doesn't build
them automatically — the capstone deployment intentionally runs the base
models unmodified. Wire these up when there's an actual latency
complaint, memory budget, or quality regression to respond to.

`classifier/optimize.py` mirrors this same philosophy for the encoder
models (`quantize_classifier`, `benchmark_classifier`, both unimplemented
stubs) — kept as a separate file rather than folded into
`generative/optimize.py` since the tooling doesn't overlap: torch/
transformers quantization and wall-clock timing there, versus Ollama's own
GGUF re-quantization and `eval_count`/`eval_duration` fields here.

## Scaling to production

What changes, roughly in order of how much it costs to do:

1. **Bigger model** — edit `config/generative.yaml`, re-run
   `docker compose up ollama-bootstrap`, update `shopassist`'s
   `OLLAMA_*_MODEL` vars to match. No other code changes.
2. **More memory** — raise `OLLAMA_MEMORY_LIMIT` in `.env`.
3. **GPU acceleration** — install the NVIDIA Container Toolkit on the
   host, uncomment the `deploy.resources.reservations.devices` block in
   `docker-compose.yml` under the `ollama` service.
4. **Pin the image** — set `OLLAMA_IMAGE_TAG` to a specific released
   version instead of `latest`, so a production deploy doesn't silently
   pick up an upstream change.
5. **Off this box entirely** — at real scale, a single Ollama container
   is still one process on one machine. At that point look at a proper
   multi-GPU serving setup like vLLM instead of scaling this compose file
   further — this project is deliberately the "one box, one process"
   version. See below for what that move actually involves.

### Reference architecture: vLLM

Not wired into the default stack — this is a migration path, and
`vllm/docker-compose.vllm.yml` is a real, runnable **overlay** for it, not
just a description of one. Worth actually using once at least one of
these is true, not before:

- Real concurrent traffic that needs continuous batching. A handful of
  sequential demo queries doesn't; Ollama serves those fine.
- A GPU is actually provisioned for the deployment. **vLLM's CPU backend
  is not competitive with Ollama/llama.cpp on CPU** — moving to vLLM
  without a GPU trades this project's simplicity for worse performance
  and gains nothing.
- Production-grade observability is actually needed. vLLM ships
  Prometheus metrics (throughput, latency, KV-cache utilization) that
  Ollama doesn't expose — a real reason to move, but only once there's
  traffic worth watching.

When one of those is true:

```bash
docker compose -f docker-compose.yml -f vllm/docker-compose.vllm.yml up vllm
```

GPU-scheduled, uses the official `vllm/vllm-openai` image directly (same
"official image, no custom Dockerfile" pattern as `ollama` itself), model
name from `VLLM_MODEL` (defaults to `meta-llama/Llama-3.2-3B-Instruct`),
published on `VLLM_PORT` (default `8200`). See the comments in that file
for the full option set.

What's the same and what isn't, moving from Ollama to this:

- **The API surface barely changes.** vLLM serves the same
  OpenAI-compatible `/v1/chat/completions` and `/v1/embeddings` shape
  Ollama does. `shopassist`'s `services/llm_inference.py` already talks
  to that shape through the `openai` client — it now reads its API key
  from `LLM_API_KEY` instead of hardcoding `"ollama"`, specifically so
  this move is a config change (`OLLAMA_API_BASE_URL` pointed at
  `http://shopassist-vllm:8000` instead, plus `LLM_API_KEY` if vLLM is
  deployed with `--api-key` auth) rather than a code change.
- **The model format isn't the same.** vLLM loads Hugging Face format
  (safetensors) checkpoints, not the GGUF tags `config/generative.yaml`
  pulls from the Ollama library today. Moving means picking an HF model
  repo (e.g. `meta-llama/Llama-3.2-3B-Instruct` instead of
  `llama3.2:3b`) and, if quantizing, using AWQ/GPTQ/FP8 rather
  than GGUF's quantization levels.
- **Embedding support isn't guaranteed at parity.** vLLM's embedding-model
  support is newer and narrower than its generation support — check the
  specific replacement for `nomic-embed-text` is actually served well
  before assuming a drop-in swap. It may be worth keeping a small Ollama
  (or other) instance around just for embeddings, at least initially.
- **`generative/optimize.py`'s placeholders don't carry over as-is.**
  They're written against Ollama's tooling — `build_custom_model` around
  `ollama create` and Modelfiles, `quantize_model` around re-pulling a
  differently-quantized Ollama tag, `benchmark_model` around Ollama's
  `eval_count`/`eval_duration` fields. A vLLM version of each would call
  AWQ/GPTQ tooling, `vllm serve` startup flags, and vLLM's own metrics
  endpoint instead — same intent, different implementation, not a
  refactor of the existing functions.
- **This runs alongside `ollama`, not instead of it, until you're sure.**
  `vllm/docker-compose.vllm.yml` only adds a service — it doesn't touch
  `ollama`/`ollama-bootstrap`. Keep the Ollama setup around for local dev
  even after adopting vLLM for production — nobody should need a GPU just
  to run the app on a laptop.

### Scaling the classifier

Shorter list — the encoder side has less to change before it's genuinely
production-shaped, since `transformers.pipeline` is already a real serving
path, not a capstone stand-in:

1. **Bigger/more accurate model** — edit `config/classifiers.yaml`,
   re-run `docker compose up classifier-bootstrap classifier`. No code
   change on either side, same as swapping a chat model.
2. **More memory / batching** — raise `CLASSIFIER_MEMORY_LIMIT` in `.env`;
   `classifier/app.py` currently classifies one request at a time, so real
   throughput needs request batching before it needs more RAM.
3. **GPU acceleration** — same pattern as `ollama`: install the NVIDIA
   Container Toolkit, add a `deploy.resources.reservations.devices` block
   to the `classifier` service, and swap the CPU-only torch wheel in
   `classifier/Dockerfile` for the CUDA build.
4. **Quantization** — `classifier/optimize.py`'s `quantize_classifier`
   stub, once profiling justifies it.

## Troubleshooting

- **`ollama-bootstrap` exits immediately, `ollama` never goes healthy** —
  check `docker compose logs ollama`; usually a port conflict
  (`OLLAMA_PORT` already in use) or not enough memory for
  `OLLAMA_MEMORY_LIMIT`.
- **First pull is slow / seems stuck** — it isn't; `docker compose logs
  -f ollama-bootstrap` streams real progress percentages. A 2GB model over
  a slow connection can genuinely take several minutes.
- **`healthcheck.py` says a model isn't installed yet** — bootstrap may
  still be running; check `docker compose ps` and the logs above before
  assuming something's broken.
- **Killed / OOM during inference** — `OLLAMA_MEMORY_LIMIT` is too tight
  for the model in `config/generative.yaml`; raise it or pick a smaller
  model.
- **`classifier` never goes healthy / `classifier-bootstrap` seems stuck**
  — same shape as the Ollama issues above: check `docker compose logs
  classifier-bootstrap` for real download progress (Hugging Face doesn't
  stream percentages the way Ollama's pull API does, but it does log per
  file), and `docker compose logs classifier` for a `CLASSIFIER_MEMORY_LIMIT`
  that's too tight for both encoder models loaded together.
- **`classify_sentiment`/`classify_feedback` return neutral/"other"
  defaults from `shopassist`** — that's `services/classifier_client.py`'s
  fail-soft behavior when the classifier service is unreachable, not a
  crash. Check `docker compose ps` here and that `CLASSIFIER_API_BASE_URL`
  in `shopassist`'s `.env` actually points at this service.

## Project structure

Two parallel, self-contained folders — one per model family — differing
only where the underlying tech genuinely differs (Ollama ships an official
image + Modelfile customization mechanism with no classifier equivalent;
the classifier is an always-on FastAPI server with no Ollama equivalent) —
plus the vLLM reference architecture, additive and off by default:

```text
shopassist-model/
├── docker-compose.yml       ollama + ollama-bootstrap, classifier + classifier-bootstrap
├── .env                     container-level config (ports, memory, image tag), git-ignored
├── config/
│   ├── generative.yaml      role -> Ollama model tag, read by generative/bootstrap.py
│   └── classifiers.yaml     task -> HF model repo, read by classifier/*.py
├── generative/
│   ├── Dockerfile             the ollama-bootstrap job's image
│   ├── requirements.txt
│   ├── bootstrap.py            pulls config/generative.yaml's models on startup
│   ├── healthcheck.py          smoke test: server + chat model + embedding model
│   ├── optimize.py             placeholders for quantization/benchmarking later
│   └── Modelfile.{router,generative,embedding}   placeholders — not built by default
├── classifier/
│   ├── Dockerfile              shared by classifier-bootstrap and classifier
│   ├── requirements.txt
│   ├── schemas.py              request/response models for the HTTP API
│   ├── bootstrap.py            downloads config/classifiers.yaml's models on startup
│   ├── app.py                  FastAPI server: /health, /v1/classify/sentiment, /v1/classify/feedback
│   └── optimize.py             placeholders for quantization/benchmarking later
└── vllm/
    └── docker-compose.vllm.yml   reference architecture, not part of the default stack
```
