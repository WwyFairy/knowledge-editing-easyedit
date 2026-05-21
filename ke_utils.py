from __future__ import annotations

import json
import os
import re
import sys
import time
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable


def sanitize_thread_env() -> None:
    value = os.environ.get("OMP_NUM_THREADS")
    if value is None:
        return
    try:
        if int(value) > 0:
            return
    except ValueError:
        pass
    os.environ["OMP_NUM_THREADS"] = "1"


sanitize_thread_env()


def ensure_parent(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, data: Any) -> None:
    path = ensure_parent(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def configure_easyedit_path() -> None:
    """Make a locally cloned EasyEdit repository importable.

    EasyEdit is not currently installable via ``pip install git+...`` because
    the repository root does not expose setup.py or pyproject.toml. Put the
    cloned repository in ./EasyEdit or set EASYEDIT_HOME to its path.
    """
    candidates = []
    env_home = os.environ.get("EASYEDIT_HOME")
    if env_home:
        candidates.append(Path(env_home))
    candidates.extend([Path.cwd() / "EasyEdit", Path.cwd().parent / "EasyEdit"])

    for candidate in candidates:
        if (candidate / "easyeditor").is_dir():
            candidate_str = str(candidate.resolve())
            if candidate_str not in sys.path:
                sys.path.insert(0, candidate_str)
            return


def timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def answer_in_text(output: str, answer: str | Iterable[str]) -> bool:
    answers = [answer] if isinstance(answer, str) else list(answer)
    normalized_output = normalize_text(output)
    return any(normalize_text(item) in normalized_output for item in answers)


def validate_facts(facts: list[dict[str, Any]]) -> None:
    required = {
        "prompt",
        "target_new",
        "ground_truth",
        "rephrase_prompt",
        "locality_prompt",
        "locality_ground_truth",
        "subject",
    }
    for index, fact in enumerate(facts):
        missing = sorted(required - set(fact))
        if missing:
            raise ValueError(f"Fact #{index} is missing fields: {', '.join(missing)}")


def load_facts(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    facts = load_json(path)
    if not isinstance(facts, list):
        raise ValueError("Dataset must be a JSON list.")
    validate_facts(facts)
    return facts[:limit] if limit else facts


def score_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    if total == 0:
        return {"count": 0, "efficacy": 0.0, "generalization": 0.0, "locality": 0.0}

    scored = []
    for row in rows:
        fact = row.get("fact", row)
        direct = row.get("prompt_output", "")
        rephrase = row.get("rephrase_output", "")
        locality = row.get("locality_output", "")
        scores = {
            "id": fact.get("id"),
            "efficacy": answer_in_text(direct, fact["target_new"]),
            "generalization": answer_in_text(rephrase, fact["target_new"]),
            "locality": answer_in_text(locality, fact["locality_ground_truth"]),
        }
        scored.append(scores)

    return {
        "count": total,
        "efficacy": round(sum(item["efficacy"] for item in scored) / total * 100, 2),
        "generalization": round(sum(item["generalization"] for item in scored) / total * 100, 2),
        "locality": round(sum(item["locality"] for item in scored) / total * 100, 2),
        "rows": scored,
    }


def current_memory() -> dict[str, float | None]:
    rss_gb = None
    cuda_allocated_gb = None
    cuda_reserved_gb = None
    try:
        import psutil

        rss_gb = psutil.Process().memory_info().rss / 1024**3
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            cuda_allocated_gb = torch.cuda.max_memory_allocated() / 1024**3
            cuda_reserved_gb = torch.cuda.max_memory_reserved() / 1024**3
    except Exception:
        pass
    return {
        "rss_gb": round(rss_gb, 3) if rss_gb is not None else None,
        "cuda_allocated_gb": round(cuda_allocated_gb, 3) if cuda_allocated_gb is not None else None,
        "cuda_reserved_gb": round(cuda_reserved_gb, 3) if cuda_reserved_gb is not None else None,
    }


@contextmanager
def timed_block() -> Iterable[dict[str, Any]]:
    stats: dict[str, Any] = {"started_at": timestamp()}
    start = time.perf_counter()
    yield stats
    stats["elapsed_sec"] = round(time.perf_counter() - start, 3)
    stats["memory"] = current_memory()


def load_model_and_tokenizer(
    model_name: str,
    dtype: str = "auto",
    device_map: str = "auto",
    local_files_only: bool = False,
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {"trust_remote_code": True}
    if device_map:
        kwargs["device_map"] = device_map
    if dtype == "float16":
        kwargs["torch_dtype"] = torch.float16
    elif dtype == "bfloat16":
        kwargs["torch_dtype"] = torch.bfloat16
    elif dtype == "float32":
        kwargs["torch_dtype"] = torch.float32
    elif dtype == "auto":
        kwargs["torch_dtype"] = "auto"

    if local_files_only:
        kwargs["local_files_only"] = True

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model.eval()
    return model, tokenizer


def generate_completion(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 24,
    temperature: float = 0.0,
) -> str:
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0:
        kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.9})
    else:
        kwargs["do_sample"] = False

    with torch.no_grad():
        output_ids = model.generate(**inputs, **kwargs)
    completion_ids = output_ids[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
