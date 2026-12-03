"""Command line tools.

    python -m backend.cli ingest docs/handbook.pdf docs/policy.pdf
    python -m backend.cli evaluate eval/dataset.json --k 5 --out eval/results.md
"""
import argparse
import glob
import sys
from pathlib import Path

from . import evaluation, store


def cmd_ingest(args) -> int:
    paths = []
    for pattern in args.pdfs:
        paths.extend(glob.glob(pattern) or [pattern])  # expand wildcards ourselves (Windows shells do not)
    for path in paths:
        try:
            info = store.ingest_pdf(path)
        except (OSError, ValueError) as exc:
            print(f"FAILED  {path}: {exc}")
            return 1
        print(f"indexed {info['source']}: {info['pages']} pages, chunks {info['chunks']}")
    return 0


def cmd_evaluate(args) -> int:
    examples = evaluation.load_dataset(args.dataset)
    rows = evaluation.run_evaluation(examples, k=args.k, include_rerank=not args.no_rerank, judge=args.judge)
    table = evaluation.format_markdown(rows, args.k, len(examples))
    print("\n" + table)
    if args.out:
        Path(args.out).write_text(table + "\n", encoding="utf-8")
        print(f"\nSaved to {args.out}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="index one or more PDFs")
    ingest.add_argument("pdfs", nargs="+")
    ingest.set_defaults(func=cmd_ingest)

    evaluate = sub.add_parser("evaluate", help="score retrieval configurations on a labelled dataset")
    evaluate.add_argument("dataset")
    evaluate.add_argument("--k", type=int, default=5)
    evaluate.add_argument("--judge", action="store_true", help="also score answer faithfulness with an LLM judge")
    evaluate.add_argument("--no-rerank", action="store_true", help="skip the Cohere rerank configuration")
    evaluate.add_argument("--out", help="write the results table to this markdown file")
    evaluate.set_defaults(func=cmd_evaluate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
