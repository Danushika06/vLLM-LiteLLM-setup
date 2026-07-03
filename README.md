# vLLM + LiteLLM Setup Guide

A practical guide to serving an open-weight LLM with **vLLM** as the
inference engine and **LiteLLM** as the API gateway.

> \[!WARNING\] Replace all placeholder credentials with strong secrets.
> Never commit real API keys, database passwords, or UI passwords to a
> public repository.

vllm-litellm-setup-guide

## 1. The Mental Model

``` text
   Client (Open WebUI, curl, your app)
            │
            │  OpenAI-style request, with a LiteLLM API key
            ▼
   ┌─────────────────────┐        ┌──────────────────────┐
   │   LiteLLM proxy     │        │Postgres (litellm-db) │
   │   :4000             │◀──────▶│keys, logs, spend     │
   │   the "front desk"  │        └──────────────────────┘
   └─────────┬───────────┘
             │  routes to the model's real endpoint
             ▼
   ┌─────────────────────┐
   │   vLLM server       │
   │   :2237             │   ← actually loads the model onto the GPU
   │   the "engine"      │
   └─────────────────────┘
             │
             ▼
        NVIDIA A40 GPU
```

vLLM = the inference engine. It loads the model weights onto the GPU and
exposes an OpenAI-compatible API (/v1/chat/completions, /v1/models,
etc.). LiteLLM = the gateway. It does not run any model itself. It
forwards requests to vLLM (and any other backends), and adds the things
vLLM lacks: API-key issuance, usage tracking, rate limits, a web UI, and
one consistent endpoint for many models. You can call vLLM directly. You
put LiteLLM in front when you want auth, logging, multiple models behind
one door, or to mix local + hosted models.

## 2. Prerequisites: The GPU Host

vLLM needs the GPU; LiteLLM does not.

``` bash
# NVIDIA driver must be present
nvidia-smi          # should list the A40

# Docker + the NVIDIA Container Toolkit (this is what makes --runtime=nvidia work)
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Sanity check that containers can see the GPU
docker run --rm --runtime=nvidia --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
```

If that last command prints your A40, the GPU plumbing is correct and
vLLM will work.

## 3. Part 1: vLLM --- The Engine

### 3.1 Get the Model Weights

vLLM serves a model from a local directory. The running container mounts
/path/to/models into the container as /models, and points at
/models/Qwen3-4B-Instruct-2507. So the weights must live on the host
first:

``` bash
cd /path/to/models

# Easiest: huggingface CLI
pip install -U "huggingface_hub[cli]"
hf download Qwen/Qwen3-4B-Instruct-2507  --local-dir ./Qwen3-4B-Instruct-2507
```

After this you should have ./Qwen3-4B-Instruct-2507/ containing
config.json, \*.safetensors, tokenizer files, etc.

### 3.2 Run vLLM

This is your actual command, formatted for readability:

``` bash
docker run -d \
  --name vllm-qwen3-4b \
  --runtime nvidia --gpus all \
  --restart unless-stopped \
  -p 2237:2237 \
  -v /path/to/models:/models \
  vllm/vllm-openai:latest \
    --model /models/Qwen3-4B-Instruct-2507 \
    --served-model-name qwen3-4b \
    --gpu-memory-utilization 0.7 \
    --max-model-len 131072 \
    --dtype bfloat16 \
    --host 0.0.0.0 --port 2237 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes
```

### 3.3 What Every Flag Means

  ---------------------------------------------------------------------------------------------
  Flag                                                      Meaning
  --------------------------------------------------------- -----------------------------------
  `--runtime nvidia --gpus all`                             Give the container the GPU. Without
                                                            this it loads on CPU (or fails).

  `-v .../models:/models`                                   Mount host weights into the
                                                            container so they persist outside
                                                            it.

  `--model /models/Qwen3-4B-Instruct-2507`                  The folder vLLM loads (path inside
                                                            the container).

  `--served-model-name qwen3-4b`                            The name clients use in API calls.
                                                            Remember this LiteLLM points at it.

  `--gpu-memory-utilization 0.7`                            Use 70% of GPU VRAM. Lower it if
                                                            other things share the GPU; raise
                                                            toward 0.9 for max KV-cache
                                                            (longer/concurrent contexts).

  `--max-model-len 131072`                                  Max context window (128K tokens).
                                                            Bigger = more VRAM reserved for the
                                                            KV cache.

  `--dtype bfloat16`                                        Weight precision. bf16 is the
                                                            standard for Ampere/A40.

  `--host 0.0.0.0 --port 2237`                              Listen on all interfaces, port
                                                            2237.

  `--enable-auto-tool-choice + --tool-call-parser hermes`   Turn on function/tool calling.
                                                            hermes is the correct parser for
                                                            Qwen3.
  ---------------------------------------------------------------------------------------------

### 3.4 Verify vLLM Works

``` bash
# List the model   confirms it loaded
curl http://localhost:2237/v1/models

# Actually run a completion
curl http://localhost:2237/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-4b",
    "messages": [{"role": "user", "content": "say hi in 3 words"}]
  }'
```

Watch the logs while the model loads (it takes a minute or two on first
start):

``` bash
docker logs -f vllm-qwen3-4b
```

Look for a line like Uvicorn running on http://0.0.0.0:2237. Do not
proceed until the two curl calls above succeed. LiteLLM is only as good
as the engine behind it.

## 4. Part 2: LiteLLM --- The Gateway

LiteLLM needs three things: a Postgres database, a config file, and the
network that lets it reach vLLM.

### 4.1 The Database

LiteLLM stores keys, users, and spend in Postgres. Your stack runs it as
litellm-db:

``` bash
docker network create litellm-net

docker run -d \
  --name litellm-db \
  --network litellm-net \
  --restart unless-stopped \
  -e POSTGRES_USER=litellm \
  -e POSTGRES_PASSWORD=YOUR_DB_PASSWORD \
  -e POSTGRES_DB=litellm \
  -v litellm-pgdata:/var/lib/postgresql/data \
  postgres:16
```

Because it's on litellm-net, LiteLLM can reach it by the name litellm-db
which is exactly what the DATABASE_URL uses.

### 4.2 The Config File

This is the heart of LiteLLM and the one piece the docker run command
does not show you. Here's a config that matches your setup. Create it at
/path/to/litellm/config.yaml:

``` yaml
model_list:
  - model_name: qwen3-4b              # the name CLIENTS will use via LiteLLM
    litellm_params:
      model: openai/qwen3-4b          # "openai/" = treat backend as OpenAI-compatible;
                                      #   "qwen3-4b" must match vLLM's --served-model-name
      api_base: http://172.17.0.1:2237/v1   # how LiteLLM reaches vLLM   SEE SECTION 5
      api_key: "none"                 # vLLM has no auth, but the field is required

general_settings:
  master_key: YOUR_LITELLM_MASTER_KEY                 # admin key + the bootstrap key for the UI/API
  database_url: "postgresql://litellm:YOUR_DB_PASSWORD@litellm-db:5432/litellm"

litellm_settings:
  drop_params: true                   # silently drop params a backend doesn't support
```

The mapping to remember:

``` text
client sends model="qwen3-4b"
        → LiteLLM matches model_name: qwen3-4b
        → forwards to api_base (vLLM) asking for model "qwen3-4b"  (the openai/ part)
        → vLLM serves it because --served-model-name was qwen3-4b
```

### 4.3 Run LiteLLM

Your actual command, formatted:

``` bash
docker run -d \
  --name litellm-proxy \
  --network litellm-net \
  --restart unless-stopped \
  -p 4000:4000 \
  -v /path/to/litellm/config.yaml:/app/config.yaml \
  -e DATABASE_URL=postgresql://litellm:YOUR_DB_PASSWORD@litellm-db:5432/litellm \
  -e LITELLM_MASTER_KEY=YOUR_LITELLM_MASTER_KEY \
  -e UI_USERNAME=admin \
  -e UI_PASSWORD='YOUR_SECURE_UI_PASSWORD' \
  ghcr.io/berriai/litellm:main-latest \
    --config /app/config.yaml --port 4000 --host 0.0.0.0
```

  ---------------------------------------------------------------------------
  Flag / Environment Variable             Meaning
  --------------------------------------- -----------------------------------
  `--network litellm-net`                 Same network as Postgres, so
                                          litellm-db resolves.

  `-v .../config.yaml:/app/config.yaml`   Mount your config in; --config
                                          points at it.

  `DATABASE_URL`                          Connection string to Postgres
                                          (mirrors what's in the config).

  `LITELLM_MASTER_KEY`                    The admin/root key. Treat it like a
                                          password.

  `UI_USERNAME / UI_PASSWORD`             Login for the web UI at :4000/ui.

  `--host 0.0.0.0 --port 4000`            Listen everywhere on port 4000.
  ---------------------------------------------------------------------------

### 4.4 Verify LiteLLM

``` bash
# Note: requests now need the LiteLLM key, not vLLM
curl http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer YOUR_LITELLM_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-4b",
    "messages": [{"role": "user", "content": "say hi in 3 words"}]
  }'
```

The UI lives at http://`<host>`{=html}:4000/ui (log in with your
configured UI username and password). From there you can mint per-user
API keys, set spend limits, and watch request logs.

## 5. The Networking Gotcha

Look carefully at the two docker run commands:

vLLM is on --network=bridge LiteLLM is on --network=litellm-net
Different networks → LiteLLM cannot reach vLLM by container name. This
is why the api_base in the config is not http://vllm-qwen3-4b:2237. That
name would never resolve. Instead the request has to leave the LiteLLM
container, hit the host, and come back in through vLLM's published port
2237. Three ways to express "the host":

  --------------------------------------------------------------------------------------
  `api_base` value                        When to use
  --------------------------------------- ----------------------------------------------
  `http://172.17.0.1:2237/v1`             The default Docker bridge gateway = the host.
                                          Works from most setups. Used in the config
                                          above.

  `http://<HOST_LAN_IP>:2237/v1`          The machine's real IP (e.g. 192.168.x.x). Most
                                          explicit; survives Docker quirks.

  `http://host.docker.internal:2237/v1`   Cleanest name but you must add
                                          --add-host=host.docker.internal:host-gateway
                                          to the LiteLLM docker run.
  --------------------------------------------------------------------------------------

The cleaner fix (recommended for a fresh build): put both containers on
litellm-net. Then they can talk by name and you skip the host hop
entirely:

``` bash
# add vLLM to the same network instead of plain bridge
docker run -d --name vllm-qwen3-4b --network litellm-net ... (rest unchanged)
```

and the config becomes simply:

``` yaml
      api_base: http://vllm-qwen3-4b:2237/v1
```

Either works. The existing live setup uses the host-IP route because the
two were started on separate networks; a from-scratch build is simpler
on one shared network.

## 6. End-to-End Test

``` bash
# 1. vLLM directly (no auth)   proves the engine
curl http://localhost:2237/v1/models

# 2. Through LiteLLM (needs the key)   proves the gateway + routing + DB
curl http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer YOUR_LITELLM_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3-4b","messages":[{"role":"user","content":"hello"}]}'
```

If (1) works but (2) fails, the problem is almost always the api_base
networking in section 5 check docker logs litellm-proxy for a connection
error.

## 7. Common Pitfalls

-   **Model name mismatch.** vLLM's --served-model-name, the model: line
    in the config (after openai/), and what the client sends must all
    agree. One typo and you get "model not found."
-   **Out-of-memory on startup.** Lower --gpu-memory-utilization or
    --max-model-len. 128K context reserves a lot of VRAM for the KV
    cache even before any request arrives.
-   **LiteLLM can't reach Postgres.** Confirm litellm-db is on
    litellm-net and healthy (docker ps); the database_url host must be
    the container name, not localhost.
-   **LiteLLM can't reach vLLM.** See section 5 never use the vLLM
    container name across different networks.
-   **Editing config.**yaml does nothing. It's mounted at start; restart
    the proxy to reload: docker restart litellm-proxy.
-   **First request is slow.** vLLM compiles/warms on the first call.
    Subsequent calls are fast.

## Quick Reference

                   vLLM                        LiteLLM
  ---------------- --------------------------- --------------------------
  **Role**         Runs the model on the GPU   Gateway / auth / logging
  **Port**         2237                        4000
  **Needs GPU?**   Yes                         No
  **Needs DB?**    No                          Yes (Postgres)
  **Auth**         None (open)                 Master key + minted keys
  **Config**       CLI flags                   config.yaml
  **UI**           None                        :4000/ui
