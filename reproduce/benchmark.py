"""Measure one encoder or a matched fusion/GraphCouple pair. See README for the factory API."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from importlib import import_module
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from graphcouple.core import Settings, _graphcouple_prepared, _prepare_gallery, avg_scores


def _demo(device, build):
    """Deterministic CPU inputs for testing the timer without weights or downloads."""
    rng = np.random.default_rng(42)
    branches = []
    for dim in (32, 48):
        images = rng.standard_normal((128, dim), dtype=np.float32)
        images /= np.linalg.norm(images, axis=1, keepdims=True)
        branches.append((images, lambda text, x=images: x[int(text)]))
    return [str(i) for i in range(16)], branches


def _local(source, cache, device, build):
    """Use the existing offline CLIP loaders with one shared gallery."""
    from .cache_builder import _vectors
    from .raw_smoke import ClipEncoder, OpenClipEncoder

    texts = (source / "queries.txt").read_text(encoding="utf-8-sig").splitlines()
    texts = [text for text in texts if text.strip()]
    models = {"clip": ClipEncoder(source / "clip", device)}
    mobile = source / "mobileclip"
    if mobile.is_dir():
        models["mobileclip"] = OpenClipEncoder(
            "local-dir:" + str(mobile.resolve()), None, device, tokenizer_dir=mobile)
    if build:
        rows = [{"path": str(p)} for p in sorted((source / "images").iterdir())
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        if not rows:
            raise ValueError("No JPEG or PNG images in the local gallery")
    branches = []
    for name, model in models.items():
        path = cache / (name + ".npy")
        if build:
            np.save(path, _vectors(rows, model.encode_images, 1))
        def encode(text, encoder=model):
            return encoder.encode_queries([{"query": text}])[0]
        branches.append((np.load(path, allow_pickle=False), encode))
    return texts, branches


def _measure(factory, device, mode, weight, warmup):
    # Each call runs in a fresh process, including model loading.
    cuda = None
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        cuda = torch.cuda
        cuda.reset_peak_memory_stats()
    with torch.inference_mode() if cuda else nullcontext():
        if isinstance(factory, tuple):
            texts, branches = _local(*factory, device, mode == "full")
        elif factory:
            module, name = factory.split(":")
            texts, branches = getattr(import_module(module), name)(device, mode == "full")
        else:
            texts, branches = _demo(device, False)
        texts, branches = list(texts), list(branches)
        if not texts or len(branches) not in (1, 2):
            raise ValueError("Provide queries and one or two (gallery, encode_text) branches")
        paired = len(branches) == 2
        images = [np.ascontiguousarray(x, dtype=np.float32) for x, _ in branches]
        n = len(images[0])
        signature = sha256(json.dumps(texts).encode())
        for x in images:
            if not n or x.ndim != 2 or len(x) != n or not np.allclose(
                np.linalg.norm(x, axis=1), 1, atol=1e-4, rtol=0
            ):
                raise ValueError("Expected aligned galleries of unit vectors")
            signature.update(str(x.shape).encode())
            signature.update(x)
        graph = paired and mode != "direct"
        gallery = _prepare_gallery(*images, n) if graph else None
        settings = Settings()

        def query(text):
            vectors = []
            for x, (_, encode) in zip(images, branches):
                v = encode(text)
                if hasattr(v, "detach"):
                    v = v.detach().float().cpu().numpy()
                v = np.asarray(v, dtype=np.float32)
                norm = np.linalg.norm(v)
                if v.shape != (x.shape[1],) or not np.isfinite(norm) or norm <= 0:
                    raise ValueError("Expected one finite nonzero vector per query and encoder")
                vectors.append(v / norm)
            scores = [x @ v for x, v in zip(images, vectors)]
            if graph:
                result = _graphcouple_prepared(*scores, gallery, weight, settings)
            elif paired:
                result = avg_scores(*scores, weight)
            else:
                result = scores[0]
            return np.argsort(-result, kind="stable")[0]

        for i in range(warmup):
            query(texts[i % len(texts)])
        if cuda:
            cuda.synchronize()
            if mode != "full":
                cuda.reset_peak_memory_stats()
        elapsed = 0.0
        first = []
        for text in texts:
            start = perf_counter()
            top = query(text)
            if cuda:
                cuda.synchronize()
            elapsed += perf_counter() - start
            first.append(int(top))
        peak = cuda.max_memory_allocated() if cuda else None
        return paired, (signature.hexdigest(), first), {
            "queries": len(texts), "mean_ms": elapsed * 1000 / len(texts),
            "peak_gib": peak / 2**30 if cuda else None,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--local", type=Path, help="CLIP snapshot, optional MobileCLIP2, images and queries")
    inputs.add_argument("--factory", help="module:function returning texts and encoder branches")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--weight", type=float, choices=(0.5, 0.75), default=0.5)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--full", action="store_true", help="Build the gallery before query-only runs")
    parser.add_argument("--gc-first", action="store_true", help="Time GraphCouple before direct fusion")
    args = parser.parse_args()
    if args.warmup < 0 or (args.factory and args.factory.count(":") != 1):
        parser.error("Use a nonnegative warmup and a module:function factory")
    if args.local:
        with TemporaryDirectory(prefix="graphcouple-") as cache:
            args.full = True
            _report(args, (args.local.resolve(), Path(cache)))
    else:
        if not args.factory and (args.device != "cpu" or args.full):
            parser.error("Supply --local or --factory for real indexing or CUDA measurements")
        _report(args, args.factory)


def _report(args, factory):

    def run(mode):
        with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
            return pool.submit(_measure, factory, args.device, mode,
                               args.weight, args.warmup).result()

    report = {"input": args.factory or ("local" if args.local else "synthetic"), "device": args.device, "warmup": args.warmup}
    if args.full:
        full_pair, full_check, full = run("full")
        report["full_peak_gib"] = full["peak_gib"]
    modes = ["graphcouple", "direct"] if args.gc_first else ["direct", "graphcouple"]
    paired, check, first = run(modes[0])
    if args.full and (full_pair != paired or full_check[0] != check[0]):
        raise ValueError("The query-only factory must reuse the gallery and queries from the full run")
    if paired:
        second_pair, other, second = run(modes[1])
        if not second_pair or check != other:
            raise ValueError("Queries, gallery vectors or first ranks differ across processes")
        report["weight_a"] = args.weight
        report[modes[0]], report[modes[1]] = first, second
        gc, direct = report["graphcouple"], report["direct"]
        report["extra_ms"] = gc["mean_ms"] - direct["mean_ms"]
        report["extra_peak_bytes"] = (round((gc["peak_gib"] - direct["peak_gib"]) * 2**30)
                                      if args.device == "cuda" else None)
    else:
        report["single"] = first
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
