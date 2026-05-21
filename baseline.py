from __future__ import annotations

import argparse

from ke_utils import (
    generate_completion,
    load_facts,
    load_model_and_tokenizer,
    timestamp,
    timed_block,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline evaluation before knowledge editing.")
    parser.add_argument("--data", default="data/facts_10.json", help="Path to the custom fact dataset.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="Hugging Face model id or local path.")
    parser.add_argument("--output", default=None, help="Output JSON path.")
    parser.add_argument("--limit", type=int, default=None, help="Optional number of facts to evaluate.")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--local-files-only", action="store_true", help="Load model/tokenizer from local cache only.")
    parser.add_argument("--mock", action="store_true", help="Do not load a model; emit old answers for pipeline checks.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    facts = load_facts(args.data, args.limit)
    output = args.output or f"results/baseline_{timestamp()}.json"

    if args.mock:
        rows = [
            {
                "fact": fact,
                "prompt_output": fact["ground_truth"],
                "rephrase_output": fact["ground_truth"],
                "locality_output": fact["locality_ground_truth"],
            }
            for fact in facts
        ]
        write_json(output, {"mode": "mock", "model": args.model, "rows": rows})
        print(f"Wrote mock baseline results to {output}")
        return

    model, tokenizer = load_model_and_tokenizer(
        args.model,
        dtype=args.dtype,
        device_map=args.device_map,
        local_files_only=args.local_files_only,
    )
    rows = []
    with timed_block() as run_stats:
        for fact in facts:
            rows.append(
                {
                    "fact": fact,
                    "prompt_output": generate_completion(
                        model, tokenizer, fact["prompt"], args.max_new_tokens, args.temperature
                    ),
                    "rephrase_output": generate_completion(
                        model, tokenizer, fact["rephrase_prompt"], args.max_new_tokens, args.temperature
                    ),
                    "locality_output": generate_completion(
                        model, tokenizer, fact["locality_prompt"], args.max_new_tokens, args.temperature
                    ),
                }
            )

    write_json(
        output,
        {
            "mode": "baseline",
            "model": args.model,
            "data": args.data,
            "generation": {"max_new_tokens": args.max_new_tokens, "temperature": args.temperature},
            "run_stats": run_stats,
            "rows": rows,
        },
    )
    print(f"Wrote baseline results to {output}")


if __name__ == "__main__":
    main()
