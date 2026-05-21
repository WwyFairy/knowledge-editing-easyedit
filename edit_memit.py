from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any

from ke_utils import configure_easyedit_path, generate_completion, load_facts, timestamp, timed_block, write_json

COUNTERFACT_URL = "https://rome.baulab.info/data/dsets/counterfact.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run batch knowledge editing with EasyEdit MEMIT.")
    parser.add_argument("--data", default=None, help="Optional local JSON dataset in project schema.")
    parser.add_argument("--source", default="counterfact", choices=["counterfact", "local"])
    parser.add_argument("--cache", default="data/counterfact.json")
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--hparams", default="hparams/MEMIT/qwen2.5-0.5b.yaml")
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Model id or local model path. Overrides hparams model_name.",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--mock", action="store_true", help="Skip EasyEdit and emit target answers.")
    return parser.parse_args()


def download_counterfact(cache: str | Path) -> Path:
    cache = Path(cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        print(f"Downloading CounterFact to {cache}")
        urllib.request.urlretrieve(COUNTERFACT_URL, cache)
    return cache


def counterfact_to_project_schema(item: dict[str, Any]) -> dict[str, Any]:
    rewrite = item["requested_rewrite"]
    subject = rewrite["subject"]
    prompt_template = rewrite["prompt"]
    prompt = prompt_template.format(subject) if "{}" in prompt_template else prompt_template
    target_new = rewrite["target_new"]["str"]
    ground_truth = rewrite["target_true"]["str"]
    paraphrases = item.get("paraphrase_prompts") or [prompt]
    return {
        "id": f"counterfact_{item.get('case_id', 'unknown')}",
        "subject": subject,
        "prompt": prompt,
        "target_new": target_new,
        "ground_truth": ground_truth,
        "rephrase_prompt": paraphrases[0],
        "locality_prompt": "The capital city of France is",
        "locality_ground_truth": "Paris",
        "source_url": COUNTERFACT_URL,
    }


def load_batch(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.source == "local":
        if not args.data:
            raise ValueError("--data is required when --source local")
        return load_facts(args.data, args.limit)

    cache = download_counterfact(args.cache)
    with cache.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    facts = [counterfact_to_project_schema(item) for item in raw[: args.limit]]
    return facts


def editor_tokenizer(editor: Any, fallback_model: str) -> Any:
    tokenizer = getattr(editor, "tok", None) or getattr(editor, "tokenizer", None)
    if tokenizer is not None:
        return tokenizer
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(fallback_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def main() -> None:
    args = parse_args()
    facts = load_batch(args)
    output = args.output or f"results/memit_{timestamp()}.json"

    if args.mock:
        rows = [
            {
                "fact": fact,
                "prompt_output": fact["target_new"],
                "rephrase_output": fact["target_new"],
                "locality_output": fact["locality_ground_truth"],
                "edit_metrics": {"mock": True},
            }
            for fact in facts
        ]
        write_json(output, {"mode": "memit_mock", "model": args.model, "rows": rows})
        print(f"Wrote mock MEMIT results to {output}")
        return

    configure_easyedit_path()
    from easyeditor import BaseEditor, MEMITHyperParams

    with timed_block() as run_stats:
        hparams = MEMITHyperParams.from_hparams(args.hparams)
        hparams.model_name = args.model
        editor = BaseEditor.from_hparams(hparams)
        metrics, edited_model, _ = editor.edit(
            prompts=[fact["prompt"] for fact in facts],
            ground_truth=[fact["ground_truth"] for fact in facts],
            target_new=[fact["target_new"] for fact in facts],
            subject=[fact["subject"] for fact in facts],
            keep_original_weight=False,
        )
        tokenizer = editor_tokenizer(editor, args.model)
        rows = []
        for index, fact in enumerate(facts, start=1):
            print(f"[MEMIT] Evaluating edited fact {index}/{len(facts)}")
            rows.append(
                {
                    "fact": fact,
                    "prompt_output": generate_completion(edited_model, tokenizer, fact["prompt"], args.max_new_tokens),
                    "rephrase_output": generate_completion(
                        edited_model, tokenizer, fact["rephrase_prompt"], args.max_new_tokens
                    ),
                    "locality_output": generate_completion(
                        edited_model, tokenizer, fact["locality_prompt"], args.max_new_tokens
                    ),
                }
            )

    write_json(
        output,
        {
            "mode": "memit",
            "source": args.source,
            "limit": args.limit,
            "hparams": args.hparams,
            "run_stats": run_stats,
            "edit_metrics": metrics,
            "rows": rows,
        },
    )
    print(f"Wrote MEMIT results to {output}")


if __name__ == "__main__":
    main()
