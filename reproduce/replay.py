"""Recompute and verify the paper results from an existing encoder cache."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .reproduction import main as reproduce

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "private-inputs/official-full29",
                        help="Cache root (default: private-inputs/official-full29)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Check inputs without replaying")
    mode.add_argument("--output", type=Path, help="New result directory (default: runs/cache-*)")
    parser.add_argument("--scores-from-index", action="store_true",
                        help="Recompute scores from image and query vectors")
    parser.add_argument("--pair", action="append", default=[], help="Restrict to a pair ID; repeatable")
    parser.add_argument("--domain", action="append", default=[],
                        help="Restrict to a cache domain; repeatable")
    parser.add_argument("--singles", choices=("all", "table1", "none"), default="all")
    args = parser.parse_args(argv)

    command = ["--cache", str(args.cache), "--paper-data", str(ROOT / "data"),
               "--singles", args.singles]
    if args.scores_from_index:
        command.append("--scores-from-index")
    for pair in args.pair:
        command.extend(("--pair", pair))
    for domain in args.domain:
        command.extend(("--domain", domain))
    if args.check_only:
        reproduce([*command, "--check-cache"])
        return

    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        args.output = ROOT / "runs" / f"cache-{stamp}-{uuid4().hex[:8]}"
    print(f"Results directory: {args.output}", flush=True)
    try:
        reproduce([*command, "--output", str(args.output), "--hash-inputs", "--verify"])
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Replay: {exc}\n")


if __name__ == "__main__":
    main()
