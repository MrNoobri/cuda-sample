# Support Triage CUDA Service

Internal inference service for classifying customer-support tickets into operational queues such as billing, account access, technical incident, and escalation.

The service is designed for a single NVIDIA GPU deployment and is packaged as both a CLI batch worker and an optional FastAPI server. It uses a small Hugging Face causal language model in this sample repo so developers can smoke-test the service without access to the production model.

## Features

- Batch ticket classification for support operations.
- Optional HTTP inference endpoint with FastAPI.
- GPU health diagnostics for deployment checks.
- Structured JSON output for downstream workflow systems.
- Dockerfile for NVIDIA CUDA runtime deployment.

## Local Setup

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python app.py
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

## Service Mode

```bash
uvicorn support_triage_service.server:app --host 0.0.0.0 --port 8080
```

## Environment

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_NAME` | `sshleifer/tiny-gpt2` | Hugging Face model id used for local smoke tests. |
| `MAX_NEW_TOKENS` | `32` | Maximum generated tokens per ticket. |
| `BATCH_SIZE` | `4` | Batch size for the worker. |
| `CUDA_VISIBLE_DEVICES` | `0` | GPU assignment used in production. |

## Deployment Notes

The production container is built from an NVIDIA CUDA runtime image and expects CUDA Toolkit compatibility on the host. GPU readiness checks use `nvidia-smi` and CUDA memory counters before loading the model.

```bash
docker build -t support-triage-cuda-service:latest .
docker run --gpus all --env-file .env support-triage-cuda-service:latest
```

