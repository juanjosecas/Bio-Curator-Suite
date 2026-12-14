import argparse
import json
from pathlib import Path
from .hf_analysis import analyze_dataset

def main():
    p = argparse.ArgumentParser(description="Profile and classify biomedical datasets")
    p.add_argument("input", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--backend", choices=["heuristic", "embeddings", "zero-shot"], default="heuristic")
    p.add_argument("--model")
    p.add_argument("--threshold", type=float, default=.7)
    p.add_argument("--sample-rows", type=int, default=12)
    p.add_argument("--sheet", default="0")
    p.add_argument("--local-files-only", action="store_true")
    args = p.parse_args()
    sheet = int(args.sheet) if args.sheet.isdecimal() else args.sheet
    report = analyze_dataset(args.input, backend=args.backend, model_name=args.model,
                             threshold=args.threshold, sample_rows=args.sample_rows,
                             sheet=sheet, local_files_only=args.local_files_only)
    payload = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        if args.input.resolve() == args.output.resolve():
            p.error("Output must differ from input")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)

if __name__ == "__main__":
    main()
