"""Harness shake-down with DeepSeek V4 Flash on Albert (development questions only; not a reading of any protocol).

    python hard2/albert_run.py S1|S2 [run.py's options]     # hard2/h3_run.py with apply() first

The owner asked on 2027-01-02 for preliminary DeepSeek runs on Albert (the French state's API, free) until the
experiments are stable; the OpenRouter arm of PROTOCOL_HARD2_V4.md (DeepSeek V4.1 Flash) waits. These are different
models: this file's results go under their own tag and are never pooled with the OpenRouter runs.
- model: deepseek-v4-flash-0731 on https://albert.api.etalab.gouv.fr/v1 (alias deepseek-v4-flash; 131,072 tokens of
  context; cost 0 as the API reports; 50 requests and 246,000 tokens per minute, as its headers state);
- the same settings as Qwen: no reasoning field is sent (the model reasons by default, as Qwen on ILAAS), temperature
  0, 25 turns, 8,000 tokens per reply, the same prompts, tools and per-query limit;
- the client's name header is the generic CLIENT_NAME; the key is ALBERT_API_KEY, from the environment only.
"""
import os

MODEL = "deepseek-v4-flash-0731"
ENV = {"PQ_MODEL": MODEL, "PQ_BASE_URL": "https://albert.api.etalab.gouv.fr/v1", "PQ_API_KEY_ENV": "ALBERT_API_KEY"}
CLIENT_NAME = "benchmark-client"
TAG = "deepseekv4f-albert-h2set"          # results/<TAG>-<arm>/dev/


def apply():
    import arms
    assert arms.MODEL == MODEL, "the Albert environment is not set (lucha/h4l_albert_cell.py)"
    make = arms.openrouter_client

    def openrouter_client():
        provider, client = make()
        client._http.headers["X-Title"] = CLIENT_NAME
        return provider, client

    arms.openrouter_client = openrouter_client
    os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/cert.pem")
