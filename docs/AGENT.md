# GraphCouple agent guide

## 1. Reproduction goal

Use this guide when asked to run GraphCouple. Work from the repository root and report in the user's language. A valid result can be a verified subset, a full replay, or a working example. Label the scope precisely.

## 2. Paper reference settings

- **Hardware.** The paper measured memory and latency on one NVIDIA GeForce RTX 4090 D (24 GB), with both encoders resident on the same GPU. Figure 1 reports 5.858 GiB of peak query memory for P03 and 15.188 GiB for Qwen3-VL-Embedding-8B. These are measured allocations. The core and index replay routes can run on CPU.
- **Software.** The [encoder roster](../data/metadata/encoders.json) records PyTorch 2.10.0+cu128 (CUDA 12.8 build) and model-specific dependencies. The reference CPU replay used Python 3.10.20 and NumPy 2.2.6.
- **Datasets.** Ext-COCO has 5,000 images and 1,332 English queries. PhotoBench validation has 1,069, 1,466 and 1,047 images in albums 1–3, with 94, 84 and 92 scored queries per language. Score Chinese and English separately and average the three albums equally. See [datasets and model downloads](../README.md#gc-models).
- **Models.** The roster includes 18 compact and 11 larger single encoders. All 15 pairs come from S02 MobileCLIP2-S2, S07 Chinese-CLIP B/16, S08 FG-CLIP2 Base, S09 EmbeddingGemma 2, S14 PE-Core-L14 and S16 FG-CLIP2 Large. Use the [pair manifest](../data/metadata/pairs.csv) for A/B order.
- **Methods.** Compare RRF (one-based ranks, constant 60), direct score fusion with 50% or 75% on A, and GraphCouple at each of those weights. Keep the [graph and reranking defaults](ALGORITHM.md) fixed.
- **Metrics.** Report mAP@R and R-precision, plus Recall, Hit and nDCG at ranks 1, 5, 10, 20, 30 and 50. Use the [evaluation protocol](REPRODUCE.md#evaluation-protocol-and-reference-results) for table comparisons.

## 3. Inspect the local environment

1. Use the requested revision or the default branch in a fresh checkout. Record `git rev-parse HEAD` and `git status --short`. Reuse an existing checkout without discarding local changes. If private access fails, request an authorized checkout. Never ask for a token in chat.
2. Read the user's goal, allowed input locations and compute budget. Check those locations and `private-inputs/` for caches, raw data and weights. Keep inputs read-only. Keep outputs local, use fresh paths under `runs/` and leave tracked files unchanged.
3. Prefer a compatible project environment. For CPU replay, prefer Python 3.10–3.12 with NumPy 2.2.6. Check the interpreter and NumPy version. If needed, create an isolated environment with `python -m venv .venv` and use its interpreter for all commands, including `python -m pip install -r requirements.txt`. On Windows the interpreter is `.venv\Scripts\python.exe`, on Linux and macOS it is `.venv/bin/python`. Avoid global installs.
4. For encoding, check [encoder dependencies and revisions](../data/metadata/encoders.json), available devices, free GPU memory and disk space. Use a compatible encoder environment and check `torch.cuda.is_available()` before selecting CUDA. Respect the user's download and GPU budget. Avoid downloading weights for an index replay.

## 4. Choose a route

Honor a requested route, pair or dataset. Otherwise select the first feasible route below. State the choice and reason before running. If a requested experiment is blocked, identify the missing inputs and label any fallback separately.

| Route | Available inputs | What it verifies |
| --- | --- | --- |
| 1. Replay on CPU | Gallery index, labels, query metadata and either scores or query vectors | Retrieval results for the selected paper scope |
| 2. Rebuild | Original images, text, labels, weights and compatible loaders | Encoding through evaluation for the selected models, or a small pipeline test |
| 3. Core only | Python and NumPy | Algorithm and metric behavior on example inputs |

## 5. Select encoders and scope

For a quick paper check, choose a complete pair using the table below. For other pairs, read [pairs.csv](../data/metadata/pairs.csv). Use **model_a_id** and **model_b_id** in that order. The sorted pair key can reverse them.

| Goal | Pair | A | B | Target |
| --- | --- | --- | --- | --- |
| Small real-data check | P08 | S09 EmbeddingGemma 2 | S02 MobileCLIP2-S2 | Ext-COCO, equal weights |
| Chinese retrieval | P01 | S16 FG-CLIP2 Large | S09 EmbeddingGemma 2 | PhotoBench Chinese, equal weights |
| README accuracy comparison | P03 | S16 FG-CLIP2 Large | S14 PE-Core-L14 | PhotoBench English, 75% on A |

Select all 15 pairs and 29 singles for a complete retrieval replay. If the local budget is tight, run one complete pair first and report the measured time and memory before scaling up. A pair-only run cannot verify the single encoders. A cache replay cannot reproduce GPU usage or live encoding latency.

## 6. Run the selected route

### Route 1 · Existing indexes

Use an authorized cache supplied separately. See the [input layout](REPRODUCE.md#environment-and-inputs) and [P08 archive instructions](REPRODUCE.md#portable-p08-cache). Substitute the actual cache path and scope in both commands. For a small P08 check run

```sh
python -m reproduce.replay --cache private-inputs/p08-ext-coco --pair P08 --domain eccv-caption --singles none --check-only
python -m reproduce.replay --cache private-inputs/p08-ext-coco --pair P08 --domain eccv-caption --singles none
```

- Run the second command only if the first reports `ready_for_selected_replay`. Prefer saved scores for archive comparison. To recompute from image and query vectors, add `--scores-from-index` to **both** commands. Gallery vectors alone cannot score queries.
- For P01 or P03 on PhotoBench, change the cache path and pair, then replace `--domain eccv-caption` with `--domain album1 --domain album2 --domain album3`. The runner separates languages and averages the three albums equally.
- For a full cache, omit the pair, domain and singles options from both commands. With all six pair encoders but no single-model evaluation, use only `--singles none` in addition to the cache and preflight options.
- If validation fails, report the failing input. Do not fabricate vectors, alter an index, or use archived rankings to fill gaps.

### Route 2 · Original images and text

For a **full rebuild**, verify `preparation-3764/runtime/`, `preparation-3764/evaluation/`, the referenced source files and `weights/` under the raw root. Follow the [adapter contract](REPRODUCE.md#rebuild-the-complete-paper-cache-from-images-and-text). Substitute the user's importable loader for `my_encoders:load`. Omit the adapter option only with a configured, authorized historical loader.

```sh
python -m reproduce.rebuild --full private-inputs/raw --adapter my_encoders:load
```

For **one paper pair**, build only the required model IDs and domains. For example, choose a fresh cache destination for P08, then run Route 1 on that destination.

```sh
python -m reproduce.cache_builder --prepared-data private-inputs/raw/preparation-3764 --weights private-inputs/raw/weights --adapter my_encoders:load --model S09 --model S02 --domain eccv-caption --output runs/p08-cache
```

For a **small pipeline test** with COCO JPEGs and annotations, check for `val2014/`, `captions_val2014.json` and `eccv_caption_to_image.json` under the raw root. Use [the small example](REPRODUCE.md#start-from-original-images-and-text) with local checkpoints or authorized downloads. It uses CLIP ViT-B/32 and MobileCLIP2-S2 on 64 images and 20 queries. This test does not verify P08.

```sh
python -m pip install -e ".[smoke]"
python -m reproduce.rebuild private-inputs/raw --device cpu
```

### Route 3 · Core algorithm

```sh
python -m graphcouple.quickstart
python -m unittest discover -s tests
```

The example uses synthetic data. Optionally run `python -m reproduce.audit` to compare bundled tables with archived CSVs. Report this as an archive check only.

### Resource measurements

For a requested hardware comparison, follow the [benchmark instructions](../README.md#gc-benchmark). Use the target encoders and weights with real queries. The built-in CPU timer uses synthetic inputs. The local CLIP example exercises the measurement pipeline with different encoders from P03.

Use batch size one, eight warm-up queries and GPU synchronization per timed query. Time text preprocessing through final ranking. Exclude loading, indexing and one-time preparation. The paper timed 1,332 Ext-COCO queries and 1,187 PhotoBench queries per language, including unscored queries. Report full-pipeline and query-only PyTorch allocation peaks separately in GiB, taking the maximum over PhotoBench albums. Compare latency in ms per query and calculate reranking overhead against direct fusion with the same inputs and weights. Report CPU-only GPU measurements as unavailable.

## 7. Verify results

- Check the exit code and read `verification.json` even if strict verification fails. Look in the replay directory or the full rebuild's `output/` subdirectory. Report status, coverage, maximum error and discrepancies. For a small raw test use `smoke.json` and `metrics/aggregate.csv` instead.
- A previous full replay matched all 185 main-table entries but exceeded the strict tolerance on two unreported P11 metrics. If this recurs, report the nonzero exit status and both discrepancies. See the [full replay notes](REPRODUCE.md#clean-replay-with-existing-indexes).
- Compare fresh outputs with [paired results](../data/results/table1_pairs.csv), [singles](../data/results/table1_singles.csv) and [Table 2](../data/results/table2.csv). Full coverage is **63 paired cells + 77 single cells + 45 Table 2 entries**. Also check the 15 pairs, 29 singles and all three settings. For P03 at 75% compare with [per-weight results](../data/results/gt_cells.csv), since Table 1 pairs use equal weights.
- Spot checks for mAP@R, direct fusion → GraphCouple, are P08 **47.65% → 48.22%**, P01 **44.55% → 46.17%**, and P03 **45.97% → 47.41%** for the targets above. Report any rounded table differences separately from strict unrounded differences. Keep the original tolerance and show the affected cells.
- If supplementary results are requested, follow the [supplementary table procedure](REPRODUCE.md#supplementary-tables). Compare the 105 S4 rows separately from the 185 main-table entries.

## 8. Report the outcome

Return a short report in the user's language.

| Section | Include |
| --- | --- |
| Environment | Commit, interpreter, package versions, CPU, GPU model and VRAM, differences from the reference setup |
| Run | Route, input type, pairs, weights, datasets, commands, wall time and local output location |
| Results | Measured value, reference, difference and coverage for each requested comparison |
| Limitations | Missing inputs, skipped checks, hardware differences and any verification failure |

Keep original query text and credentials out of the report. Distinguish measured timings from archived figures. State what ran, what matched and what remains unverified. A demo, archive check or subset cannot establish full reproduction.
