"""Ingestion orchestrator.

Phase 1 — loading, Phase 2 — chunking and Phase 3 — embedding/upsert are
implemented. Later phases append retrieval and generation.

Usage:
    ./groww ingest                  # run every implemented stage, in order
    ./groww ingest --stage load     # only fetch + snapshot the corpus
    ./groww ingest --stage chunk    # only rebuild chunks from the snapshot
    ./groww ingest --stage embed    # only embed + upsert a new collection
    ./groww ingest --dry-run        # build and validate, write nothing
"""

from __future__ import annotations

import argparse
import sys

from src.stages import chunker, embedder
from src.stages.loader import LoadError, format_report, load_corpus_pages

STAGES = ("load", "chunk", "embed")
DEFAULT_STAGE = "all"


def run_load(dry_run: bool) -> int:
    try:
        report = load_corpus_pages(dry_run=dry_run)
    except LoadError as exc:
        print(f"load aborted: {exc}", file=sys.stderr)
        return 1
    print(format_report(report))
    return 0 if report.ok else 1


def run_chunk(dry_run: bool) -> int:
    return chunker.run(dry_run=dry_run)


def run_embed(dry_run: bool) -> int:
    return embedder.embed_and_upsert(dry_run=dry_run)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.ingest", description=__doc__)
    parser.add_argument(
        "--stage",
        choices=(*STAGES, DEFAULT_STAGE),
        default=DEFAULT_STAGE,
        help=f"pipeline stage to run (default: {DEFAULT_STAGE})",
    )
    parser.add_argument("--dry-run", action="store_true", help="validate without writing")
    args = parser.parse_args(argv)

    selected = STAGES if args.stage == DEFAULT_STAGE else (args.stage,)
    runners = {"load": run_load, "chunk": run_chunk, "embed": run_embed}

    for stage in selected:
        code = runners[stage](args.dry_run)
        if code != 0:
            print(f"stage failed: {stage}", file=sys.stderr)
            return code

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
