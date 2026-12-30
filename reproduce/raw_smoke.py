"""Encode a small, deterministic ECCV Caption subset from raw JPEGs and text."""
import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

from .cache_builder import build
from .cache import sha256
from .reproduction import run

DOMAIN = "eccv-caption"
PAIR = "SMOKE01"
A = "CLIP_B32"
B = "MOBILECLIP_S2"
CLIP_REPO = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
MOBILE_REPO = "timm/MobileCLIP2-S2-OpenCLIP"
MOBILE_REVISION = "ac6b37c8fc40b62b623d09ed228a6f0c9bc29fe6"


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _ids(values):
    return sorted({str(x) for x in values}, key=int)


def select_raw_inputs(image_root, captions_file, relevance_file, n_queries, gallery_size, seed):
    """Select queries, their positives, then distractors from the ECCV gallery."""
    if n_queries < 1 or gallery_size < 2:
        raise ValueError("The smoke test needs a positive query count and at least two gallery images.")
    coco = json.loads(captions_file.read_text(encoding="utf-8"))
    labels = json.loads(relevance_file.read_text(encoding="utf-8"))
    captions = {str(rec["id"]): rec["caption"] for rec in coco["annotations"]}
    filenames = {str(rec["id"]): rec["file_name"] for rec in coco["images"]}
    eligible = _ids(q for q, refs in labels.items() if q in captions and refs)
    if len(eligible) < n_queries:
        raise ValueError(f"Only {len(eligible)} ECCV queries have captions and positive references.")
    rng = Random(seed)
    rng.shuffle(eligible)
    per_query_budget = (gallery_size - 1) // n_queries
    shortlist = [q for q in eligible if len(labels[q]) <= per_query_budget]
    if len(shortlist) >= n_queries:
        eligible = shortlist
    else:
        eligible.sort(key=lambda q: len(labels[q]))
    truth = {}
    positives = set()
    for q in eligible:
        refs = _ids(labels[q])
        if len(positives.union(refs)) < gallery_size:
            truth[q] = refs
            positives.update(refs)
            if len(truth) == n_queries:
                break
    if len(truth) != n_queries:
        raise ValueError(f"Only {len(truth)} queries fit the gallery; increase --gallery-size.")
    qids = _ids(truth)
    available = {str(i) for refs in labels.values() for i in refs}
    if positives - filenames.keys():
        raise ValueError("The COCO image metadata is missing positives required by the ECCV annotations.")
    distractors = sorted((available & filenames.keys()) - positives, key=int)
    n_extra = gallery_size - len(positives)
    if not 0 <= n_extra <= len(distractors):
        raise ValueError(f"Choose a gallery size between {len(positives)} and {len(positives) + len(distractors)}.")
    gallery = []
    image_root = image_root.resolve()
    for image_id in _ids(positives | set(rng.sample(distractors, n_extra))):
        path = (image_root / filenames[image_id]).resolve()
        if not path.is_relative_to(image_root) or not path.is_file():
            raise ValueError(f"Original gallery image is missing or outside the image root: {path}")
        gallery.append({"image_id": image_id, "path": str(path)})
    queries = [{"query_id": q, "query": captions[q], "language": "en"} for q in qids]
    references = [{"query_id": q, "relevant_image_ids": truth[q]} for q in qids]
    return gallery, queries, references


class ClipEncoder:
    def __init__(self, snapshot, device):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device
        self.processor = CLIPProcessor.from_pretrained(snapshot, local_files_only=True)
        self.model = CLIPModel.from_pretrained(snapshot, local_files_only=True).to(device).eval()

    def encode_images(self, rows):
        from PIL import Image

        images = []
        for row in rows:
            with Image.open(row["path"]) as image:
                images.append(image.convert("RGB"))
        batch = self.processor(images=images, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            values = self.model.get_image_features(**batch)
        return (values if self.torch.is_tensor(values) else values.pooler_output).float().cpu().numpy()

    def encode_queries(self, rows):
        batch = self.processor(text=[row["query"] for row in rows], padding=True,
                               truncation=True, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            values = self.model.get_text_features(**batch)
        return (values if self.torch.is_tensor(values) else values.pooler_output).float().cpu().numpy()


class OpenClipEncoder:
    def __init__(self, model_name, pretrained, device, tokenizer_dir=None):
        import open_clip
        import torch

        self.torch = torch
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=device,
        )
        self.model.eval()
        if tokenizer_dir is None:
            self.tokenize = open_clip.get_tokenizer(model_name)
        else:
            # The MobileCLIP config names a Hub tokenizer. Use the tokenizer
            # from the same local snapshot for this offline replay.
            self.tokenize = open_clip.tokenizer.HFTokenizer(
                str(tokenizer_dir), context_length=77, local_files_only=True,
            )

    def encode_images(self, rows):
        from PIL import Image

        images = []
        for row in rows:
            with Image.open(row["path"]) as image:
                try:
                    images.append(self.preprocess(image.convert("RGB")))
                except OSError as exc:
                    raise ValueError(f"Could not decode {row['path']}") from exc
        torch = self.torch
        with torch.inference_mode():
            matrix = self.model.encode_image(torch.stack(images).to(self.device))
        return matrix.float().cpu().numpy()

    def encode_queries(self, rows):
        with self.torch.inference_mode():
            tokens = self.tokenize([row["query"] for row in rows]).to(self.device)
            matrix = self.model.encode_text(tokens)
        return matrix.float().cpu().numpy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path, help="COCO val2014 JPEG directory")
    parser.add_argument("--captions", required=True, type=Path, help="COCO captions_val2014.json")
    parser.add_argument("--eccv-labels", required=True, type=Path, help="ECCV eccv_caption_to_image.json")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--queries", type=int, default=20)
    parser.add_argument("--gallery-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--clip-dir", type=Path, help="Local Hugging Face OpenAI ViT-B/32 snapshot")
    parser.add_argument("--mobileclip-dir", type=Path, help="Local OpenCLIP MobileCLIP2-S2 snapshot")
    args = parser.parse_args(argv)
    if args.cpu_threads < 1 or args.batch_size < 1:
        parser.error("CPU thread and batch sizes must be positive")
    if args.output.resolve().is_relative_to(args.images.resolve()):
        parser.error("Choose an output directory outside the image dataset")
    if args.clip_dir is not None and not args.clip_dir.is_dir():
        parser.error("--clip-dir must point to an existing directory")
    if args.mobileclip_dir is not None and not args.mobileclip_dir.is_dir():
        parser.error("--mobileclip-dir must point to an existing directory")
    stamp = perf_counter()
    gallery, queries, refs = select_raw_inputs(
        args.images, args.captions, args.eccv_labels, args.queries, args.gallery_size, args.seed,
    )
    try:
        import open_clip
        import torch
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        parser.exit(2, f"Install the optional smoke dependencies first: pip install -e '.[smoke]' ({exc})\n")
    torch.set_num_threads(args.cpu_threads)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    source = out / "prepared"
    protocol = out / "protocol"
    (source / "runtime").mkdir(parents=True)
    (source / "evaluation").mkdir()
    (protocol / "metadata").mkdir(parents=True)
    _write_jsonl(source / "runtime/gallery-eccv-caption.jsonl", gallery)
    _write_jsonl(source / "runtime/queries-eccv-caption.jsonl", queries)
    _write_jsonl(source / "evaluation/eccv-answers.jsonl", refs)
    (protocol / "metadata/pairs.csv").write_text(
        f"pair_id,pair_key,model_a_id,model_b_id\n{PAIR},{A}__{B},{A},{B}\n", encoding="utf-8",
    )
    mobile = args.mobileclip_dir
    if mobile is None:
        mobile = Path(snapshot_download(
            MOBILE_REPO, revision=MOBILE_REVISION,
            allow_patterns=["open_clip_config.json", "open_clip_model.safetensors",
                            "tokenizer*.json", "vocab.json", "merges.txt", "special_tokens_map.json"],
        ))
    clip = args.clip_dir
    if clip is None:
        clip = Path(snapshot_download(
            CLIP_REPO, revision=CLIP_REVISION,
            allow_patterns=["config.json", "model.safetensors", "pytorch_model.bin",
                            "preprocessor_config.json", "tokenizer*.json", "vocab.json",
                            "merges.txt", "special_tokens_map.json"],
        ))
    clip_weights = next((clip / filename for filename in ("model.safetensors", "pytorch_model.bin")
                         if (clip / filename).is_file()), None)
    if clip_weights is None:
        raise ValueError(f"No CLIP model weights found in {clip}")
    roster = {
        A: {"id": A, "name": "OpenAI CLIP ViT-B/32", "revision": sha256(clip_weights)},
        B: {"id": B, "name": "MobileCLIP2-S2 OpenCLIP",
            "revision": sha256(mobile / "open_clip_model.safetensors")},
    }
    _write_json(protocol / "metadata/encoders.json", list(roster.values()))

    def encoder(spec, _):
        if spec["id"] == A:
            return ClipEncoder(clip, args.device)
        return OpenClipEncoder("local-dir:" + str(mobile.resolve()), None,
                               args.device, tokenizer_dir=mobile)

    print(f"Encoding {len(gallery)} original COCO images and {len(queries)} captions", flush=True)
    build(source, out / "cache", roster, encoder, (A, B), (DOMAIN,), out, args.batch_size)
    run(out / "cache", out / "metrics", protocol, domains=(DOMAIN,), scores_from_index=True,
        write_rankings=True, hash_inputs=True, emit_paper_tables=False)
    _write_json(out / "smoke.json", {
        "scope": "raw_eccv_subset",
        "gallery_images": len(gallery),
        "queries": len(queries),
        "seed": args.seed,
        "encoders": list(roster.values()),
        "captions_sha256": sha256(args.captions),
        "labels_sha256": sha256(args.eccv_labels),
        "preexisting_encoder_cache_used": False,
        "torch": torch.__version__,
        "open_clip": open_clip.__version__,
        "device": args.device,
        "elapsed_seconds": round(perf_counter() - stamp, 2),
    })
    print(f"Raw smoke metrics: {out / 'metrics/aggregate.csv'}")


if __name__ == "__main__":
    main()
