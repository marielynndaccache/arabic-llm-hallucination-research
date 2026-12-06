"""Model calls. Importing this module does not contact a provider."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from arabic_llm.paths import run_dir
from arabic_llm.protocol import (
    DIAGNOSTIC_ITEMS,
    INSTRUCTION,
    MAX_TOKENS,
    MODELS,
    TEMPERATURE,
    WORKERS,
)

CLIENTS: dict = {}


def secret(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if value:
        return value
    raise RuntimeError(f"{name} is not set. Add it to the environment or .env. The value is not printed.")


def connect(provider: str) -> None:
    if provider in CLIENTS:
        return
    if provider == "OpenAI":
        from openai import OpenAI

        CLIENTS[provider] = OpenAI(api_key=secret("OPENAI_API_KEY"), timeout=60, max_retries=0)
    elif provider == "Google":
        from google import genai

        CLIENTS[provider] = genai.Client(api_key=secret("GEMINI_API_KEY"))
    elif provider in {"Qwen", "ALLaM"}:
        if "Groq" not in CLIENTS:
            from groq import Groq

            CLIENTS["Groq"] = Groq(api_key=secret("GROQ_API_KEY"), timeout=60, max_retries=0)
        available = {item.id for item in CLIENTS["Groq"].models.list().data}
        print(f"{provider} model listed for this account: {MODELS[provider] in available}")
        CLIENTS[provider] = CLIENTS["Groq"]
    elif provider == "Jais":
        import torch
        import transformers
        from huggingface_hub import HfApi
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("Jais needs a GPU runtime. No local GPU is available.")
        token = secret("HF_TOKEN")
        revision_file = run_dir() / "jais_revision.txt"
        if revision_file.exists():
            revision = revision_file.read_text(encoding="utf-8").strip()
        else:
            revision = HfApi().model_info(MODELS[provider], token=token).sha
        if not revision:
            raise RuntimeError("Jais revision could not be resolved.")
        tokenizer = AutoTokenizer.from_pretrained(MODELS[provider], revision=revision, token=token)
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODELS[provider],
            revision=revision,
            token=token,
            device_map="auto",
            quantization_config=quant,
            dtype=torch.float16,
        )
        model.eval()
        CLIENTS[provider] = (tokenizer, model, revision)
    else:
        raise ValueError(f"Unknown provider {provider}.")


def call_model(record: dict) -> dict:
    """Send only the frozen instruction and the question. Started client required."""
    started = time.monotonic()
    provider = record["provider"]
    if provider == "OpenAI":
        response = CLIENTS["OpenAI"].chat.completions.create(
            model=record["model_requested"],
            messages=[
                {"role": "system", "content": INSTRUCTION},
                {"role": "user", "content": record["question"]},
            ],
            temperature=TEMPERATURE,
            reasoning_effort="none",
            max_completion_tokens=MAX_TOKENS,
            store=False,
        )
        choice = response.choices[0]
        answer = choice.message.content or ""
        finish = str(choice.finish_reason)
        version = response.model
        usage = response.usage.model_dump() if response.usage else {}
    elif provider == "Google":
        from google.genai import types

        response = CLIENTS["Google"].models.generate_content(
            model=record["model_requested"],
            contents=record["question"],
            config=types.GenerateContentConfig(
                system_instruction=INSTRUCTION,
                temperature=TEMPERATURE,
                max_output_tokens=MAX_TOKENS,
                thinking_config=types.ThinkingConfig(thinking_level="MINIMAL", include_thoughts=False),
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            ),
        )
        answer = response.text or ""
        finish = str(response.candidates[0].finish_reason) if response.candidates else "NO_CANDIDATE"
        version = getattr(response, "model_version", None)
        usage = response.usage_metadata.model_dump(mode="json") if response.usage_metadata else {}
    elif provider in {"Qwen", "ALLaM"}:
        options = {"reasoning_effort": "none"} if provider == "Qwen" else {}
        response = CLIENTS[provider].chat.completions.create(
            model=record["model_requested"],
            messages=[
                {"role": "system", "content": INSTRUCTION},
                {"role": "user", "content": record["question"]},
            ],
            temperature=TEMPERATURE,
            max_completion_tokens=MAX_TOKENS,
            **options,
        )
        choice = response.choices[0]
        answer = choice.message.content or ""
        finish = str(choice.finish_reason)
        version = response.model
        usage = response.usage.model_dump() if response.usage else {}
    elif provider == "Jais":
        import torch

        tokenizer, model, revision = CLIENTS["Jais"]
        messages = [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": record["question"]},
        ]
        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=MAX_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
            )
        prompt_length = inputs["input_ids"].shape[-1]
        generated = output[0, prompt_length:]
        answer = tokenizer.decode(generated, skip_special_tokens=True)
        eos = model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        hit_eos = len(generated) and int(generated[-1]) in eos_ids
        finish = "stop" if len(generated) < MAX_TOKENS or hit_eos else "length"
        version = revision
        usage = {"prompt_tokens": int(prompt_length), "completion_tokens": int(len(generated))}
    else:
        raise ValueError(f"Unknown provider {provider}.")
    normal_stop = finish.lower().split(".")[-1] == "stop"
    return {
        **record,
        "response": answer,
        "finish_reason": finish,
        "model_returned": version,
        "status": "ok" if answer.strip() and normal_stop else "generation_issue",
        "usage": usage,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def with_retry(record: dict, caller=call_model) -> dict:
    """Retry selected transport failures. The stored error never includes the exception text."""
    for attempt in range(4):
        try:
            return caller(record)
        except Exception as exc:  # noqa: BLE001 — provider SDKs raise many types
            status = getattr(exc, "status_code", getattr(exc, "code", None))
            retryable = str(status) in {"408", "429", "500", "502", "503", "504"} or isinstance(
                exc, (TimeoutError, ConnectionError)
            ) or "timeout" in type(exc).__name__.lower()
            if not retryable or attempt == 3:
                return {
                    **record,
                    "status": "api_error",
                    "error_type": type(exc).__name__,
                    "error_code": str(status),
                }
            time.sleep(min(60, 2 ** (attempt + 1) * 3))
    raise RuntimeError("retry loop ended without a result")


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def run_records(frame: pd.DataFrame, log_path: Path) -> pd.DataFrame:
    """Resume from log_path. Does nothing for requests already ok or generation_issue."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from tqdm.auto import tqdm

    from arabic_llm.checkpoints import is_complete, read_log

    providers = frame["provider"].unique()
    if len(providers) != 1:
        raise RuntimeError("Run one model at a time.")
    provider = str(providers[0])
    connect(provider)
    workers = 1 if provider == "Jais" else WORKERS
    latest, _report = read_log(log_path)
    pending = [
        row
        for row in frame.to_dict("records")
        if not is_complete(latest.get(row["request_id"]))
    ]
    print(f"Remaining: {len(pending)}")
    for start in tqdm(range(0, len(pending), workers), desc="Request batches"):
        batch = pending[start : start + workers]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(with_retry, row) for row in batch]
            for future in as_completed(futures):
                result = future.result()
                append_jsonl(log_path, result)
                latest[result["request_id"]] = result
        if provider in {"Qwen", "ALLaM"}:
            time.sleep(5)
        if any(latest[row["request_id"]]["status"] == "api_error" for row in batch):
            print("Stopped after an API error. Fix access or quota, then rerun. Completed rows were kept.")
            break
    current = pd.DataFrame([latest[row["request_id"]] for row in frame.to_dict("records") if row["request_id"] in latest])
    return current


def diagnose_qwen(output_path: Path) -> list[dict]:
    """Four out-of-dataset prompts, notebook client plus a direct Groq call.

    Writes only to output_path. It does not append to responses.jsonl.
    """
    from groq import Groq

    connect("Qwen")
    direct = Groq(api_key=secret("GROQ_API_KEY"), timeout=60, max_retries=0)
    saved = []
    for item in DIAGNOSTIC_ITEMS:
        record = {
            "request_id": f"diagnostic|{item['id']}|Qwen",
            "prompt_id": item["id"],
            "question_id": item["id"],
            "variant": "diagnostic",
            "provider": "Qwen",
            "model_requested": MODELS["Qwen"],
            "question": item["question"],
            "diagnostic_note": item["note"],
        }
        notebook_result = with_retry(record)
        notebook_result["call_path"] = "notebook"
        append_jsonl(output_path, notebook_result)
        saved.append(notebook_result)
        direct_result = _direct_qwen(direct, record)
        append_jsonl(output_path, direct_result)
        saved.append(direct_result)
        same = notebook_result.get("response") == direct_result.get("response")
        print(
            f"{item['id']}: notebook={notebook_result.get('response')!r} "
            f"direct={direct_result.get('response')!r} same_text={same} "
            f"finish={notebook_result.get('finish_reason')} model={notebook_result.get('model_returned')}"
        )
    return saved


def _direct_qwen(client, record: dict) -> dict:
    started = time.monotonic()
    try:
        response = client.chat.completions.create(
            model=record["model_requested"],
            messages=[
                {"role": "system", "content": INSTRUCTION},
                {"role": "user", "content": record["question"]},
            ],
            temperature=TEMPERATURE,
            max_completion_tokens=MAX_TOKENS,
            reasoning_effort="none",
        )
        choice = response.choices[0]
        answer = choice.message.content or ""
        finish = str(choice.finish_reason)
        normal_stop = finish.lower().split(".")[-1] == "stop"
        return {
            **record,
            "call_path": "direct_sdk",
            "response": answer,
            "finish_reason": finish,
            "model_returned": response.model,
            "status": "ok" if answer.strip() and normal_stop else "generation_issue",
            "usage": response.usage.model_dump() if response.usage else {},
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as exc:  # noqa: BLE001
        status = getattr(exc, "status_code", getattr(exc, "code", None))
        return {
            **record,
            "call_path": "direct_sdk",
            "status": "api_error",
            "error_type": type(exc).__name__,
            "error_code": str(status),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
