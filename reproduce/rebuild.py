"""Run the raw ECCV sample or rebuild the complete paper cache."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path,
                        help="Raw input directory (default: private-inputs/raw)")
    parser.add_argument("--output", type=Path, help="New result directory (default: runs/raw-*)")
    parser.add_argument("--full", action="store_true", help="Build and evaluate all paper inputs")
    parser.add_argument("--adapter", help="Override the historical encoder factory for --full")
    parser.add_argument("--device", default="cpu", help="Inference device for the ECCV example")
    parser.add_argument("--clip-dir", type=Path, help="Local CLIP checkpoint for the ECCV example")
    parser.add_argument("--mobileclip-dir", type=Path,
                        help="Local MobileCLIP2 checkpoint for the ECCV example")
    args = parser.parse_args(argv)
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        args.output = ROOT / "runs" / f"raw-{stamp}-{uuid4().hex[:8]}"
    try:
        rebuild(args)
    except (OSError, ValueError, ImportError, KeyError) as exc:
        parser.exit(1, f"Rebuild: {exc}\n")


def rebuild(args):
    source = (args.input or ROOT / "private-inputs/raw").resolve()
    output = args.output.resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Raw input directory does not exist: {source}")
    if any(output.is_relative_to(path) for path in (source, ROOT / "data")):
        raise ValueError("Choose a new output directory outside the raw input and repository data")
    if args.full:
        from .reproduction import main as replay
        from .cache_builder import main as build

        if args.device != "cpu" or args.clip_dir or args.mobileclip_dir:
            raise ValueError("Full replay gets its device and model configuration from the adapter")
        adapter = args.adapter or "reproduce.adapters:load"
        for folder in (source / "preparation-3764", source / "weights"):
            if not folder.is_dir():
                raise FileNotFoundError(f"Full rebuild input directory does not exist: {folder}")
        output.mkdir(parents=True, exist_ok=False)
        cache = output / "cache"
        print(f"Results directory: {output}", flush=True)
        build(["--prepared-data", str(source / "preparation-3764"),
               "--weights", str(source / "weights"), "--adapter", adapter,
               "--roster", str(ROOT / "data/metadata/encoders.json"), "--output", str(cache)])
        replay(["--cache", str(cache), "--paper-data", str(ROOT / "data"),
                "--output", str(output / "output"), "--hash-inputs", "--verify"])
        return

    if args.adapter:
        raise ValueError("--adapter requires --full")
    from .raw_smoke import main as smoke

    command = ["--images", str(source / "val2014"),
               "--captions", str(source / "captions_val2014.json"),
               "--eccv-labels", str(source / "eccv_caption_to_image.json"),
               "--output", str(output), "--device", args.device]
    for flag, value in (("--clip-dir", args.clip_dir), ("--mobileclip-dir", args.mobileclip_dir)):
        if value is not None:
            command.extend((flag, str(value)))
    print(f"Results directory: {output}", flush=True)
    smoke(command)


if __name__ == "__main__":
    main()
