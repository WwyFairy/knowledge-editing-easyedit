from __future__ import annotations

import argparse
import gc
from typing import Any

from ke_utils import configure_easyedit_path, generate_completion, load_facts, timestamp, timed_block, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Edit facts one by one with EasyEdit ROME.")
    parser.add_argument("--data", default="data/facts_10.json")
    parser.add_argument("--hparams", default="hparams/ROME/qwen2.5-0.5b.yaml")
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Model id or local model path. Overrides hparams model_name.",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--mock", action="store_true", help="Skip EasyEdit and emit target answers.")
    parser.add_argument("--continue-on-error", action="store_true")
    return parser.parse_args()


def editor_tokenizer(editor: Any, fallback_model: str) -> Any:
    tokenizer = getattr(editor, "tok", None) or getattr(editor, "tokenizer", None)
    if tokenizer is not None:
        return tokenizer
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(fallback_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def run_mock(facts: list[dict[str, Any]], args: argparse.Namespace, output: str) -> None:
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
    write_json(output, {"mode": "rome_mock", "model": args.model, "rows": rows})
    print(f"Wrote mock ROME results to {output}")


def main() -> None:
    args = parse_args()
    facts = load_facts(args.data, args.limit)
    output = args.output or f"results/rome_{timestamp()}.json"

    if args.mock:
        run_mock(facts, args, output)
        return

    configure_easyedit_path()
    from easyeditor import BaseEditor, ROMEHyperParams

    rows = []
    with timed_block() as run_stats:
        for index, fact in enumerate(facts, start=1):
            print(f"[ROME] Editing {index}/{len(facts)}: {fact.get('id', fact['subject'])}")
            editor = None
            edited_model = None
            try:
                hparams = ROMEHyperParams.from_hparams(args.hparams)
                hparams.model_name = args.model
                editor = BaseEditor.from_hparams(hparams)
                metrics, edited_model, _ = editor.edit(
                    prompts=[fact["prompt"]],
                    ground_truth=[fact["ground_truth"]],
                    target_new=[fact["target_new"]],
                    subject=[fact["subject"]],
                    keep_original_weight=False,
                )
                tokenizer = editor_tokenizer(editor, args.model)
                rows.append(
                    {
                        "fact": fact,
                        "prompt_output": generate_completion(
                            edited_model, tokenizer, fact["prompt"], args.max_new_tokens
                        ),
                        "rephrase_output": generate_completion(
                            edited_model, tokenizer, fact["rephrase_prompt"], args.max_new_tokens
                        ),
                        "locality_output": generate_completion(
                            edited_model, tokenizer, fact["locality_prompt"], args.max_new_tokens
                        ),
                        "edit_metrics": metrics,
                    }
                )
            except Exception as exc:
                if not args.continue_on_error:
                    raise
                rows.append({"fact": fact, "error": repr(exc)})
            finally:
                del edited_model
                del editor
                gc.collect()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    write_json(
        output,
        {
            "mode": "rome",
            "data": args.data,
            "hparams": args.hparams,
            "run_stats": run_stats,
            "rows": rows,
        },
    )
    print(f"Wrote ROME results to {output}")


if __name__ == "__main__":
    main()
