# Sales AI Copilot (full-stack PoC)

A full-stack assistant for enterprise sellers: **account briefs, meeting preparation, next-best-actions and Q&A**, every claim cited back to a source record. It runs on synthetic CRM data and enforces enterprise controls (role- and territory-based access at retrieval time, PII redaction before any model call, prompt-injection defence, audit log) with observability (trace IDs, JSON logs, Prometheus metrics, OpenTelemetry spans) and an evaluation gate in CI.

**Why:** a portfolio project for production generative-AI applications in enterprise sales workflows: React/TypeScript front end, typed FastAPI back end, hybrid RAG on a vector database, an agentic tool-calling workflow, a pluggable LLM layer with NVIDIA NIM as the primary hosted option, and the testing, CI/CD and deployment artefacts around it.

**Live demo: https://sales-ai-copilot-fullstack.vercel.app** (offline mode, synthetic data, no key needed). Pick a persona under "Acting as" to see access control change which accounts, records and citations appear. On Vercel the React build is served as static files and the FastAPI app runs as a Python function ([api/index.py](api/index.py), [vercel.json](vercel.json)). Vercel's Python cannot load SQLite extensions, so the entry point swaps in `pysqlite3-binary` there; the app code is the same as in the containers.

> All companies, people, emails, phone numbers and products are fictional (`backend/scripts/generate_data.py`). The default LLM mode is a **deterministic offline generator, not an LLM**. It lets the whole pipeline run with no API key and makes the tests reproducible. No LLM-mode results are reported because no LLM key was available while this was built.

![Account brief](docs/account-brief.png)

## Architecture

```mermaid
flowchart LR
  UI["React + TypeScript SPA<br/>Accounts, Brief + NBA, Meeting prep, Ask"] -->|"REST, X-User-Id, types generated from OpenAPI"| API["FastAPI<br/>trace middleware, Pydantic models"]
  API --> AG["Agent orchestrator"]
  AG -->|"1. plan (LLM or rules)"| LLM
  AG -->|"2. tool calls, each policy-checked"| TOOLS["crm_lookup, opportunity_data,<br/>product_catalogue, calendar"]
  AG -->|"3. hybrid search + access predicate"| VS[("SQLite: sqlite-vec KNN<br/>+ FTS5 BM25, RRF fusion")]
  AG -->|"4. guard"| GR["Injection scan, quarantine,<br/>spotlighting"]
  GR -->|"5. redact"| PII["PII redaction<br/>(placeholders)"]
  PII --> LLM{{"LLM provider interface"}}
  LLM --> OFF["offline (default)<br/>deterministic extractive"]
  LLM --> NIM["openai_compat<br/>NVIDIA NIM / vLLM / Ollama"]
  LLM --> GEM["gemini (optional)"]
  LLM -->|"6. JSON"| VAL["Pydantic + citation check,<br/>retry once, then fallback"]
  VAL -->|"7. restore PII, groundedness"| API
  AG --> AUD[("Audit log JSONL")]
  API --> OBS["/metrics, JSON logs,<br/>OTel spans"]
  TOOLS --> DATA[("Synthetic CRM JSON")]
  VS --> DATA
```

Request flow for `POST /api/ask` (the workflows use a fixed tool plan instead of step 1):

1. **Plan**: the model (or the offline rule planner) returns a `ToolPlan` JSON. The plan can only narrow scope: an account the user cannot see is dropped.
2. **Tools**: deterministic tools run *as the caller*, each applying the access policy itself.
3. **Retrieve**: hybrid search. The caller's territory, record-type and sensitivity predicate is in the SQL of both the KNN query and the BM25 query, so out-of-scope records are never scored.
4. **Guard**: evidence matching injection patterns is quarantined (its text is replaced) and evidence is wrapped in `<evidence>` tags that the system prompt marks as untrusted data.
5. **Redact**: emails, phone numbers and known contact names become `[EMAIL_1]`, `[PHONE_1]`, `[PERSON_1]` before any provider call.
6. **Generate and validate**: JSON is parsed and validated against the Pydantic schema. Citations to IDs that were not supplied are removed. One retry with the validation error, then fallback to the offline generator (recorded in `meta.fallback_reason`).
7. **Post-process**: placeholders are restored for the authorised user, a lexical groundedness check runs, and an audit entry and metrics are written.

## Run it

Prerequisites: Python 3.14 (3.12+ should work but was not tested), Node 24, npm. SQLite must allow extension loading (true for the python.org Windows build used here).

```powershell
# from the project root
python -m venv .venv
.venv\Scripts\python -m pip install -r backend/requirements-dev.txt

# backend on :8000 (offline mode, no key needed)
cd backend
..\.venv\Scripts\python -m uvicorn app.main:create_app --factory --port 8000
# OpenAPI docs: http://localhost:8000/docs   metrics: http://localhost:8000/metrics

# front end on :5173 (second terminal; proxies /api to :8000)
cd frontend
npm ci
npm run dev
```

Use the "Acting as" selector to switch between the SDR, account executive and sales manager personas and see access control change what the assistant can use.

### Tests, evaluation and checks

```powershell
cd backend
..\.venv\Scripts\python -m pytest -q                 # unit + API tests
..\.venv\Scripts\python -m eval.run_eval --gate      # offline evaluation gate
cd ..\frontend
npm test                                             # vitest + Testing Library
npm run build                                        # tsc type-check + Vite production build
cd ..
.venv\Scripts\python scripts/validate_manifests.py   # Kubernetes / compose / CI YAML checks
```

Regenerate artefacts: `python backend/scripts/generate_data.py` (synthetic data), `python backend/scripts/export_openapi.py` then `npm run gen:api` (OpenAPI spec and TypeScript types).

### LLM providers (one interface, chosen by environment)

| Mode | Settings | Notes |
|---|---|---|
| Offline (default) | nothing, or `LLM_PROVIDER=offline` | Rule-based planner and extractive generator. Deterministic. Not an LLM. |
| NVIDIA NIM (API catalog) | `NVIDIA_API_KEY=nvapi-...` (auto-selects `openai_compat`) | `LLM_BASE_URL` defaults to `https://integrate.api.nvidia.com/v1`. `LLM_MODEL` defaults to `meta/llama-3.3-70b-instruct`; confirm the model is still listed in the catalog. |
| Self-hosted NIM, vLLM, Ollama | `LLM_PROVIDER=openai_compat`, `LLM_BASE_URL=http://host:port/v1`, `LLM_MODEL=...`, optional `LLM_API_KEY` | Same code path; for example Ollama at `http://localhost:11434/v1`. |
| Gemini (optional) | `GEMINI_API_KEY=...` or `LLM_PROVIDER=gemini` | REST `generateContent` with JSON response MIME type. |

`LLM_API_KEY` takes precedence over `NVIDIA_API_KEY`. `LLM_JSON_MODE=true` also sends `response_format={"type":"json_object"}` for servers that support it, and `LLM_EXTRA_BODY` merges a JSON object into the request body for server-specific switches (for example `{"chat_template_kwargs": {"enable_thinking": false}}` on a reasoning model); it cannot override `model` or `messages`. **The NIM path has now been run against the live NVIDIA API catalog** (see [Live run on NVIDIA NIM](#live-run-on-nvidia-nim)). The Gemini client is still covered by mocked HTTP only.

Embeddings: `EMBEDDER=hash` (default; deterministic feature hashing, no download) or `EMBEDDER=fastembed` (local `BAAI/bge-small-en-v1.5` ONNX model through fastembed, about 65 MB downloaded once into `backend/.models`, then offline). Install with `pip install -r backend/requirements-local-embeddings.txt`. `EMBEDDER=finetuned` loads a bge-small fine-tuned on this corpus from `backend/.models/bge-small-en-v1.5-sales-ft` (ONNX through fastembed, no torch at runtime); build it with [backend/finetune](backend/finetune/README.md). If the files are missing, startup fails with instructions rather than falling back silently.

## Results (real, offline mode, run on 2026-11-24)

**Tests:** backend `pytest`: **65 passed** (2 of them load the locally built fine-tuned embedder and are skipped when it is absent, as in CI). Front end `vitest`: **3 passed** (citation chips, empty state, and the Ask page sending the acting user's ID and rendering a cited answer). Front end production build: **succeeded** (`tsc` clean; JS bundle 275 kB, 86.6 kB gzipped). Manifest validation: 9 Kubernetes documents, compose and CI files parsed, no problems.

**Evaluation** (`backend/eval/golden.json`: 33 questions = 22 direct, 5 paraphrased with little keyword overlap, 5 access-control negatives, 1 injection probe; plus a sweep of 5 personas x 12 accounts x 3 workflows). 96 responses and 129 model requests were inspected.

| Metric | hash embedder | fastembed bge-small |
|---|---|---|
| Evidence hit rate (expected source reached the model; tools + retrieval) | 0.963 | 0.963 |
| Retrieval-only hit@6: vector / keyword / hybrid | 0.963 / 0.926 / 0.963 | 1.000 / 0.926 / 0.963 |
| Paraphrased subset hit@6: vector / keyword / hybrid | 0.8 / 0.6 / 0.8 | 1.0 / 0.6 / 0.8 |
| Citation hit rate (an expected source was cited) | 0.815 | 0.815 |
| Citation validity (cited IDs that were in the supplied evidence) | 1.0 | 1.0 |
| Answer contains the expected fact | 0.815 (22/22 direct, 0/5 paraphrased) | 0.815 |
| Groundedness, lexical proxy (Ask / workflows) | 1.0 / 1.0 | 1.0 / 1.0 |
| **Access-control leakage** (records outside the caller's scope in evidence or citations) | **0** | **0** |
| Negative-case violations / unauthorised requests not given 404 | 0 / 0 | 0 / 0 |
| Injection text reaching a model / appearing in output | 0 / 0 | 0 / 0 |
| Planted injection note retrieved and quarantined | 20 times | 20 times |
| Contact PII values found in model prompts | 0 | 0 |

How to read this honestly:

- Groundedness of 1.0 is **by construction**: the offline generator copies sentences from the evidence. The check exists for LLM modes, where it would measure something real; it is a word-overlap proxy, not an entailment model.
- The offline generator scores 0/5 on paraphrased questions because it matches words. Retrieval found the right record for most of them; turning that into an answer needs an LLM.
- With the local model, vector-only retrieval found all 5 paraphrases but hybrid found 4: reciprocal rank fusion let a weak keyword ranking push a correct vector hit out of the top 6. A reranker (for example a NeMo Retriever reranking NIM) or weighted fusion is the next step.
- The golden set is small (27 positive questions) and written by the same author as the data, so these numbers show the pipeline works and catch regressions; they are not a benchmark.
- The evaluation caught a real bug during development: phone numbers with fewer than 10 digits (`+45 3555 181`) were not redacted. The rule was changed to accept 8+ digits after a `+`, and the gate now enforces `pii_values_in_prompts == 0`.
- CI gate thresholds (`GATES` in `run_eval.py`) are regression gates set at or just below the offline baseline, except leakage, injection and PII, which must be exactly 0.

### Embedder fine-tune: bge-small on a laptop CPU (no measurable gain)

[backend/finetune](backend/finetune/README.md) fine-tunes `BAAI/bge-small-en-v1.5` with a contrastive loss (MultipleNegativesRankingLoss with mined hard negatives). It trained on 796 synthetic questions (LLM plus templates) in 42 minutes on CPU, was exported to ONNX and is selectable with `EMBEDDER=finetuned`. Because the golden set is too easy to show a difference, a **68-question hand-written paraphrase test set was written and frozen before training**, and the baseline was measured on it first.

| Frozen test set, MRR@10 | base bge-small | fine-tuned | difference (95% CI) |
|---|---|---|---|
| vector, access-filtered | 0.817 | 0.838 | +0.021 (-0.061, +0.107) |
| hybrid, access-filtered (app default) | 0.867 | 0.844 | -0.024 (-0.081, +0.032) |
| vector, all 115 chunks visible | 0.770 | 0.804 | +0.035 (-0.051, +0.124) |

On held-out *synthetic* validation questions, vector MRR rose from 0.751 to 0.956. On the hand-written test set, the changes are within noise in both directions. The likely reason is that the generated questions reuse the records' words (65% content-word overlap with the answer passage versus 22% for the test questions). With `EMBEDDER=finetuned` the golden gate passes with identical metrics and zero leakage. The default embedder is unchanged.

Transfer to accounts left out of training was not measured (that run was stopped on the shared CPU). The accurate summary is "fine-tuned and measured: no significant gain on held-out paraphrases", not "improved retrieval".

### Open-model LLM fine-tune and GPU serving (run once on two Kaggle T4 GPUs)

[llm_finetune](llm_finetune/README.md) trains an open model for the Ask task and serves it efficiently, so the `openai_compat` provider can point at a model fine-tuned for this app. `make_dataset.py` runs 889 seller questions (24 intents, SDR, AE and manager personas, 12 accounts) through the app's own planner, retrieval, access control, injection quarantine and PII redaction, captures the exact prompt the app sends, and pairs it with a deterministic target built from the structured record that holds the fact (cited, with PII placeholders), or with the app's abstention when the persona did not receive that record. Test accounts are never seen in training, and the 237-row test set was frozen (SHA-256) before any training. A generated, self-contained notebook QLoRA-fine-tunes `Qwen2.5-1.5B-Instruct` (4-bit NF4 base; transformers, peft, trl, bitsandbytes) on a free Kaggle or Colab T4, scores base vs fine-tuned with the app's own validators (schema, citation validity with the independent access oracle, abstention, fact accuracy, ROUGE-L, bootstrap intervals), then serves the merged model with vLLM 0.32.0 and compares fp16 with GPTQ W4A16 (tokens/s, latency p50/p95 at concurrency 1, 8 and 16, time to first token, peak GPU memory) and tensor parallel 2 vs 1. `eval_endpoint.py` scores any OpenAI-compatible endpoint through the app's own provider.

**Status: run once on Kaggle (two Tesla T4 GPUs, 29 November 2026), one seed; every number is in [results_kaggle_t4x2.json](llm_finetune/results/results_kaggle_t4x2.json) and explained in the [folder README](llm_finetune/README.md#results-from-the-gpu-run).** On the 237-row frozen test set (accounts never seen in training), with 95% intervals:

- Fine-tuned vs base: valid JSON 1.000 vs 0.734, correct abstention 0.932 vs 0.178, behaviour accuracy 0.823 vs 0.578 (paired +0.245, +0.169 to +0.325).
- The cost: it wrongly abstains on 0.226 of answerable questions (base 0.000), and its fact-accuracy (+0.037, -0.043 to +0.116) and citation-hit (+0.055, -0.031 to +0.140) gains over the base model are not significant. Against the app's offline generator, fact accuracy is +0.152 (+0.067 to +0.232).
- Serving with vLLM 0.32.0: GPTQ W4A16 cut the weights from 2.98 to 1.12 GiB with no significant quality change and raised single-stream output from 45.8 to 77.7 tokens/s on one T4; tensor parallel 2 gave 221.1 tokens/s at concurrency 8 against 133.9 on one GPU.
- Data-parallel training (PyTorch DDP, NCCL over PCIe, two T4s): 1.93x training tokens/s (833.7 to 1,608.3), 96.5% scaling efficiency at the same per-GPU work ([details](llm_finetune/README.md#data-parallel-training-benchmark); weak scaling with gradient accumulation 8, so communication is a small share of each step).
- The TP=2 figure of 707.6 tokens/s at concurrency 16 is not a clean result: the load test resends the same prompts, and only the TP=2 server's KV cache could hold all of them, so prefix caching skipped most of the prefill.

Verified before the GPU run: the dataset build and its leakage checks; the scorer (the app's offline generator: 0.68 behaviour accuracy, 0.58 fact accuracy, 0.35 on held-out question wordings); `eval_endpoint.py` over real HTTP through the app's provider against a stub server (the prompts the live app builds match all 237 frozen ones); and the whole notebook as a CPU smoke run. Its dataset checks add 7 tests to the backend suite (65 pass).

### Live run on NVIDIA NIM

The `openai_compat` provider was pointed at the hosted NVIDIA API catalog (`https://integrate.api.nvidia.com/v1`,
`nvidia/nemotron-3.5-lightning-30b-a3b`) and run twice: the app's own golden evaluation, and the frozen 237-row test
set from [llm_finetune](llm_finetune/README.md) scored by the same validators as the fine-tuned model. Raw results:
[backend/eval/results](backend/eval/results) and [llm_finetune/results](llm_finetune/results).

**Reasoning has to be turned off for this app.** On the default chat template the model emits a reasoning block
before the JSON, so only 0.677 of responses parsed. With
`LLM_EXTRA_BODY={"chat_template_kwargs": {"enable_thinking": false}}` that rose to 0.996, and the app's golden
answer-fact rate went from 0.741 to 0.926.

**Golden evaluation through NIM** (33 questions, 131 model requests, thinking off): evidence hit rate 1.000,
citation hit rate 0.963, citation validity 1.000, answer fact rate 0.926, groundedness 1.000, access leakage 0,
prompt injections reaching the model 0, PII values in prompts 0. One negative case (`n02`) failed the gate: no
restricted record was retrieved, but the refusal text repeated a term the case forbids. The offline generator passes
the same case, so this is a model-wording failure, not a retrieval or access failure.

**Hosted 30B vs the fine-tuned 1.5B**, on the rows both completed (228 of 237; 9 HTTP errors on the free tier), with
paired 95% intervals:

| Metric | Offline generator | Base 1.5B | Fine-tuned 1.5B | Hosted 30B (NIM) | Fine-tuned minus hosted |
|---|---|---|---|---|---|
| Valid JSON | 1.000 | 0.728 | 1.000 | 0.996 | +0.004 (0.000 to +0.013) |
| Right action (answer or refuse) | 0.667 | 0.579 | 0.825 | 0.860 | -0.035 (-0.101 to +0.031) |
| Fact correct, answerable rows | 0.563 | 0.690 | 0.734 | **0.949** | **-0.215** (-0.285 to -0.146) |
| Citation hit, answerable rows | 0.595 | 0.684 | 0.741 | **0.968** | **-0.228** (-0.304 to -0.158) |
| Fact correct, held-out wordings | 0.337 | 0.627 | 0.627 | **0.916** | **-0.289** (-0.398 to -0.181) |
| Correct refusal, should-refuse rows | 0.571 | 0.186 | **0.943** | 0.586 | **+0.357** (+0.243 to +0.471) |
| False refusal, answerable rows (lower is better) | 0.281 | 0.000 | 0.226 | **0.018** | |

**What that means.** The fine-tune bought format compliance and refusal behaviour, not knowledge: the hosted 30B
model is significantly better at getting the fact right and citing it, and the gap is widest on question wordings the
fine-tune never saw. The fine-tuned 1.5B wins only on refusing when a fact is missing or out of scope, and it pays
for that with 22.6% false refusals against the hosted model's 1.8%. For this app the honest reading is that a small
fine-tune is a cost and control trade-off, not an accuracy win, and that the refusal policy belongs in the
application rather than in the weights.

**Limits.** One hosted model, one day, one run each; the free tier forced a throttling wrapper (1.6 s minimum spacing,
retry on 429/5xx) around the provider, so the per-row times in those files include waiting and are **not** latency
measurements; 9 rows still failed and are excluded. The hosted model was not fine-tuned on this task, and the
fine-tuned model is 20x smaller and was served locally.

## What was not done or not verified

- **The Gemini provider has never been called live**; only mocked-HTTP tests cover it. The NIM path has been run live (below), but on one hosted model, one day, over a rate-limited free tier.
- **The open-model fine-tune ([llm_finetune](llm_finetune/README.md)) has one GPU run** (Kaggle, two T4s, one seed, synthetic templated data). Not run: other seeds, the Colab and CUDA 12.9 routes, the FP8 fallback, the tunnel cell, and `eval_endpoint.py` or the live app against the real vLLM server. The fp16 TP=2 throughput at concurrency 16 is a prefix-cache artefact and needs a rerun with the cache controlled.
- **Containers**: Docker is not installed on the development machine. Both images (`backend`, `frontend`) are built by the GitHub Actions `images` job (built, not pushed; passing since 24 Nov 2026), but the containers were never started and `docker-compose.yml` was never run. The Kubernetes manifests were validated statically (`scripts/validate_manifests.py`), not applied to a cluster.
- Authentication is a demo `X-User-Id` header with fixed personas. Production would use OIDC/JWT from the company identity provider, with role and territory taken from token claims.
- No streaming responses, so time-to-first-token is not measured.
- Prompt-injection and PII detection are heuristics (regex plus a dictionary of known contact names). They are layered with spotlighting and output validation, but a determined attacker or an unknown name format can get past heuristics.
- A Playwright end-to-end test was not added. The UI was checked by running the backend and `vite preview` together and taking headless-browser screenshots (`docs/`).

## Capabilities demonstrated

| Capability | Where it shows up here |
|---|---|
| Full-stack engineering: modern front end, back end, APIs, data services, integrations, cloud | React 19 + TypeScript + Vite SPA (`frontend/`), FastAPI with typed Pydantic contracts and an OpenAPI spec (`backend/app/main.py`, `models.py`), TypeScript types generated from that spec, SQLite data and vector service, HTTP integrations with NIM and Gemini |
| Integrating generative AI models, retrieval systems and agentic workflows into production apps for sales | `agent.py`: plan, tool calls, hybrid retrieval, structured output, citation validation, fallback; account brief, meeting prep and next-best-action workflows |
| Architecture for performance, availability, observability, security, scalability, maintainability | Stage latency histograms, stateless API with probes and HPA, policy in one module (`security.py`), provider interface, fallback on model failure, typed contracts end to end |
| Testing, CI/CD, monitoring, production readiness | 65 pytest + 3 vitest tests, evaluation gate, `.github/workflows/ci.yml` (tests, OpenAPI/type drift checks, eval gate, manifest checks, image builds), `/metrics`, JSON logs, audit log |
| RAG, vector databases | sqlite-vec KNN with metadata filtering, FTS5 BM25, reciprocal rank fusion, retrieval ablation in the evaluation |
| AI evaluation | `backend/eval/`: hit rate, citation accuracy, groundedness proxy, leakage, injection and PII checks, CI gate |
| LLM APIs | One provider interface: OpenAI-compatible (NIM, vLLM, Ollama), Gemini, offline |
| Responsible AI, data privacy, access controls | Retrieval-time RBAC and territory filtering, 404 instead of 403 to avoid revealing records, PII redaction and restore, injection quarantine, audit log, the model cannot widen scope |
| Kubernetes, containers, microservices, infrastructure as code | Dockerfiles, compose, Kubernetes Deployment/Service/HPA/ConfigMap/Secret template with kustomize (images built in CI; never run or applied to a cluster, see above) |
| NVIDIA AI stack | NIM's OpenAI-compatible endpoint is the default remote provider. NeMo Retriever (embedding and reranking), NeMo Guardrails (input and output rails), Triton and TensorRT-LLM (self-hosted serving) are natural next steps; they are not used here |

## Layout

```
backend/
  app/            FastAPI app: main (routes, middleware), agent, tools, vectorstore, embeddings,
                  llm (providers), offline (deterministic generator), security, privacy,
                  guardrails, observability, audit, models, config, data_store
  data/           synthetic CRM JSON (generated)
  eval/           golden.json, run_eval.py, results/
  finetune/       embedder fine-tune: frozen test set, training data, train/export/eval scripts, results/
  scripts/        generate_data.py, export_openapi.py
  tests/          pytest suites
  openapi.json    exported spec (source for front-end types)
frontend/
  src/api         generated schema.d.ts, typed client
  src/pages       Accounts, AccountBrief (+ next-best-actions), MeetingPrep, Ask
  src/components  citations and source drawer, trace/guardrail panel
llm_finetune/     open-model QLoRA fine-tune + vLLM serving notebook (Kaggle/Colab T4), dataset builder,
                  frozen test set, scorer, endpoint evaluator, results/ (one Kaggle T4 x2 run)
deploy/k8s/       Kubernetes manifests + kustomization
api/index.py      Vercel entry point for the live demo (with vercel.json, .vercelignore, requirements.txt)
scripts/          validate_manifests.py
docs/             UI screenshots (headless browser, offline mode)
.github/workflows/ci.yml
```
