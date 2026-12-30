# Reproduce the GraphCouple paper

Choose one of three routes. For automatic environment and encoder selection, give your coding agent the [agent guide](AGENT.md). For manual setup, use the [quick start](../README.md#gc-quick-start) and the commands below.

| Route | When to use it | First check |
| --- | --- | --- |
| [1. Reuse existing indexes](#clean-replay-with-existing-indexes) | You have a cache and labels | Validate the chosen pair and domains on CPU |
| [2. Rebuild from images and text](#start-from-original-images-and-text) | You have raw data and compatible models | Try the small example or [prepare the full rebuild](#rebuild-the-complete-paper-cache-from-images-and-text) |
| [3. Use the core algorithm](#core-algorithm) | You want to compare methods or have no dataset | Run the self-contained ranking example |

Install the engine commands with `python -m pip install -e .` for advanced options below.

## Environment and inputs

Python 3.10 or newer is required. Install the root [requirements](../requirements.txt) to use NumPy 2.2.6, the version used for the archive comparison. For the engine entry points, also install the package in editable mode. The encoder runtime versions are recorded in [encoders.json](../data/metadata/encoders.json).

Use the published evaluation cohort. Ext-COCO contains 5,000 images and 1,332 English queries. PhotoBench validation uses three separate albums with 94, 84 and 92 scored queries per language. Empty references and held-out test queries do not contribute to the reported metrics. The runners keep A/B order fixed according to [pairs.csv](../data/metadata/pairs.csv).

Keep inputs in the ignored `private-inputs/` directory or pass a separate cache path. The code uses the repository license. The input data, relevance labels, vectors, saved scores, and model weights follow their own access and redistribution terms.

Use an authorized cache with this directory layout:

```text
<cache>/
  preparation-3764/
    evaluation/
      eccv-answers.jsonl
      photobench-validation.jsonl
  attempt-direct-gpu3-001/
    <Sxx or Bxx>/
      <eccv-caption or album1/album2/album3>/
        index.json
        queries.jsonl
        scores.npy                 # reuse-scores route
        image-vectors.npy          # existing gallery index vectors
        query-vectors.npy          # rescore-from-index route
```

`index.json` contains ordered `image_ids` and `image_vector_path`. `queries.jsonl` requires `query_id` and zero-based `score_row`. The historical files may also contain `language`, `split`, `status` and the original text in `query`. The replay does not read query text. PhotoBench replay needs the validation/test distinction and the query language (metadata or the historical ID suffix). Ext-COCO does not need a split field. The portable P08 cache retains query IDs and score-row metadata. Each relevance record contains `query_id` and `relevant_image_ids`. Both encoders must use the same gallery and query order. Provide one finite cosine score and one unit-normalized vector per image. Encoder embedding dimensions may differ. Image vector files are found beside the index first. The original archive can also refer to a reused absolute vector path. When copying the cache to another system, place the reused vector next to the index or rewrite that index to the actual local path. Use `--hash-inputs` to record the exact file identities in a replay.

## Clean replay with existing indexes

```sh
python -m reproduce.replay --cache /path/to/cache --check-only
python -m reproduce.replay --cache /path/to/cache
```

The replay command defaults to an authorized cache at `private-inputs/official-full29/`. A full saved-score preflight checks 374 files. Replay creates a fresh output directory under `runs/` and runs the strict checker after computing the results. The portable full-cache run matched all 185 main-table entries and the displayed values in Tables S1–S4. The strict checker also compares unrounded archive metrics. Two unreported P11 metrics showed differences of about 0.000108 percentage points, reproduced with both the original and portable caches.

These differences exceed the absolute tolerance of `1e-8` on a 0–1 scale. When they recur, the replay writes its results and `verification.json`, then exits with code 1. Check `table_differences` for displayed values and `discrepancies` for unrounded metrics. Report both, including any differences beyond the two known P11 metrics.

Use a fresh checkout or checkout of the chosen commit. Keep the input cache outside it, and write each replay to a new output directory. `index.json` supplies image IDs and vector locations. The two routes both use the existing image index and generate all rankings and metrics anew.

| Route | Start from | Behavior |
| --- | --- | --- |
| Existing scores | `scores.npy` and image vectors | Reuse the encoder scores and recompute the retrieval rankings and metrics. |
| Existing indexes | `image-vectors.npy` and `query-vectors.npy` | Use `--scores-from-index` to perform the same float32 matrix–vector scoring as the historical encoder worker, then generate rankings and metrics. |

A directory holding only image vectors still needs query vectors or matching precomputed scores, plus evaluation labels. Replaying either route does not require image encoding or index construction.

```sh
graphcouple-reproduce --cache /path/to/cache --scores-from-index --check-cache --hash-inputs
graphcouple-reproduce --cache /path/to/cache --scores-from-index --output runs/main-index --hash-inputs
graphcouple-check --run runs/main-index
```

Omit `--scores-from-index` if working from saved scores instead. The replay reads the model and pair manifests from `data/metadata/`; the checker opens the archived results only after new metrics exist. For a strict isolation test, pass `--paper-data <protocol-directory>` to `graphcouple-reproduce`, where the directory contains only a copy of `data/metadata/`. Run `graphcouple-check --run <output>` from the original repository checkout afterward. A run cannot write into its input cache or the paper-data directory, and an existing output directory is rejected. Rankings are regenerated from the selected scores.

The full main run covers 29 singles and all 15 pairs. The 15 paired comparisons require only the six compact encoders, whereas the larger-model comparisons in Table 1 and the abstract need those single-model results. `--singles table1` recomputes the single encoders shown in Table 1; the default `--singles all` recomputes all 29. `--singles none` selects a paired-only run with the six compact caches. `--pair P08 --domain eccv-caption --singles none` is a smaller real-data check. The module form `python -m reproduce.reproduction` accepts the same options.

### Portable P08 cache

The optional `p08-ext-coco.zip` covers P08 (EmbeddingGemma 2 + MobileCLIP2-S2) on Ext-COCO with 5,000 images and 1,332 scored queries. The archive contains saved scores, gallery and query vectors, and relevance labels. The index paths are relative to the index files. Query metadata contains IDs and score-row fields. Data access is granted separately.

If you have an authorized copy, run the commands below from the repository root. Compare the first line's SHA-256 with `p08-ext-coco.zip.sha256` before extracting. A successful preflight reports nine matched files for the selected score source.

```sh
python -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('p08-ext-coco.zip').read_bytes()).hexdigest())"
python -m zipfile -e p08-ext-coco.zip private-inputs
python -m reproduce.reproduction --cache private-inputs/p08-ext-coco --pair P08 --domain eccv-caption --singles none --check-cache --hash-inputs
python -m reproduce.replay --cache private-inputs/p08-ext-coco --pair P08 --domain eccv-caption --singles none
```

| Metric (%) | Equal fusion | RRF | GraphCouple |
| --- | ---: | ---: | ---: |
| mAP@R | 47.65 | 47.37 | 48.22 |
| Recall@20 | 77.11 | 77.05 | 77.68 |

The saved-score run is checked against the six displayed table cells and the archived P08 metrics. To regenerate scores from the supplied vectors, add `--scores-from-index` to the preflight and replay commands. Floating-point differences in that mode can affect the strict checker and occasionally a rounded result. Use the saved-score run to check the reference values above.

The run writes per-query metrics, per-album and per-cohort means, main-table CSVs, and an environment manifest. `--write-rankings` also writes the complete permutations with their source score-row indices. `graphcouple-check --run <output>` compares unrounded recomputed metrics to the frozen data, within a stated tolerance, and checks the formatted paper cells. `verification.json` reports checked-versus-expected cells for the main tables, complete pair/encoder cohorts, and which settings were skipped. A passing partial run is identified as partial; supplementary coverage is outside these main-table totals. Query-level output stays in the user-controlled output directory.

## Start from original images and text

This entry point starts with the [ECCV Caption annotations](https://github.com/naver-ai/eccv-caption) and the original COCO val2014 JPEGs and caption file. It does not need a lab runtime manifest, image embeddings, score matrices or previous rankings.

```sh
python -m pip install -e ".[smoke]"
python -m reproduce.rebuild
```

Place the val2014 image directory and both annotation JSON files in `private-inputs/raw/`, or pass a directory with the same layout to `python -m reproduce.rebuild`. The small example uses 20 captions and 64 images. It deterministically selects captions whose full positive sets fit in the small gallery, then adds distractors. It encodes every selected image and caption with [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) and [MobileCLIP2-S2 OpenCLIP](https://huggingface.co/timm/MobileCLIP2-S2-OpenCLIP), runs the five retrieval configurations, and writes fresh embeddings, scores, rankings and metrics. Supply `--clip-dir` and `--mobileclip-dir` to use local snapshots offline. The output is a smoke-test result for a small gallery and a test pair; use the full-data workflow below to verify paper numbers.

Results are written to `metrics/aggregate.csv` and `metrics/query_metrics.jsonl` in the new run directory. `smoke.json` records dataset metadata and weight hashes, runtime versions, scope and timing.

## Rebuild the complete paper cache from images and text

The [encoder roster](../data/metadata/encoders.json) records the 29 checkpoint revisions, runtime dependencies and parameter dtypes. A full rebuild requires the prepared manifests, the original images and query text, the matching weights, and encoder adapters that implement the recorded preprocessing. The historical adapter bridge requires a separately authorized loader checkout.

For the full raw-data path, put the prepared manifests and model weights in `private-inputs/raw/preparation-3764/` and `private-inputs/raw/weights/`. Set `GRAPHCOUPLE_OFFICIAL_REPO` to the authorized checkout and use `python -m reproduce.rebuild --full`. The output contains a new cache and a replay. Supply a custom encoder with `--adapter module:function`. To run the stages separately, use the package module and the installed engine command:

```sh
python -m reproduce.cache_builder --prepared-data private-inputs/preparation-3764 --weights private-inputs/weights --adapter my_encoders:load --output private-inputs/regenerated
graphcouple-reproduce --cache private-inputs/regenerated --output runs/from-raw --verify
```

The module containing `load(spec, weights_root)` must be importable. It returns an object with `encode_images(gallery_rows)` and `encode_queries(query_rows)` that emit one embedding per row. Put the dataset's `gallery-<domain>.jsonl` and `queries-<domain>.jsonl` files under `runtime/` within the prepared input, and the reference JSONLs under `evaluation/`. The adapter reads source paths and texts from those prepared rows and must use the original model-specific preprocessing, prompts and pooling. The builder records a cache hash manifest and uses row-wise float32 cosine scoring. Floating-point and model-runtime changes can affect rankings, so check the regenerated cache against the archive.

This repository supplies the cache producer and recorded roster. Running all 29 encoders from raw data requires the compatible adapters, model weights and dataset preparation described above. This release has validated ranking and evaluation against the true historical cache, plus the cache-builder interface on local synthetic inputs. The raw-to-cache stage for the 29 real encoder runs has not been rerun on a clean external environment.

## Core algorithm

Run `python -m graphcouple.quickstart` with Python and NumPy. The example compares GraphCouple, RRF and weighted fusion on synthetic inputs. For your own data, follow the [algorithm guide](ALGORITHM.md). Use `python -m unittest discover -s tests` to check the implementation. The separate `python -m reproduce.audit` command verifies archived tables without rerunning retrieval.

## Supplementary tables

For Tables S1–S3, use the full replay with all 29 encoders and 15 pairs.
The aggregate CSV contains the 20 metrics used in the accompanying result data.
The manuscript repository renders the LaTeX tables and figures.

Generate the Table S4 intervals from a completed replay:

```sh
python -m reproduce.intervals runs/<run>
```

This uses 10,000 paired query resamples to estimate 95% percentile intervals
for the mAP@R change from equal-weight fusion to equal-weight fusion with
GraphCouple. The full run writes 105 rows to `table_s4_intervals.csv`:
15 pairs times seven groups, consisting of Ext-COCO and PhotoBench's three
albums in each language. Compare these rows with the
[Table S4 reference](../data/results/table_s4_intervals.csv).

## Evaluation protocol and reference results

The reference tables use the R07-GT protocol. The five configurations are RRF with constant 60 and one-based ranks, direct fusion at A-side weights 0.50 and 0.75, and GraphCouple at the same two weights. The [algorithm guide](ALGORITHM.md) lists the graph and reranking defaults. Retrieval cutoffs are 1, 5, 10, 20, 30 and 50. PhotoBench metrics are computed per album and language, then averaged with equal album weights for each language.

The [result CSVs](../data/results/) hold the archived single-encoder, RRF and GraphCouple metrics, the reported [paired Table 1](../data/results/table1_pairs.csv), [single-encoder Table 1](../data/results/table1_singles.csv), [Table 2](../data/results/table2.csv), and [Table S4](../data/results/table_s4_intervals.csv). Run `python -m reproduce.audit` to check the main tables directly against the archived metrics.
