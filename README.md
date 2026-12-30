<a name="graphcouple"></a>
<h1 align="center">GraphCouple</h1>
<h1 align="center">Stronger &nbsp; Smaller &nbsp; Faster</h1>
<p align="center"><strong>Training-Free Dual-Graph Reranking for Text-to-Image Retrieval</strong></p>

<p align="center">
  <strong>English</strong> · <a href="README-CN.md">简体中文</a>
</p>
<p align="center">
  <img alt="arXiv coming soon" src="https://img.shields.io/badge/arXiv-coming_soon-B31B1B?style=flat-square">
  <a href="#gc-install"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white"></a>
  <a href="requirements.txt"><img alt="NumPy 2.2.6" src="https://img.shields.io/badge/NumPy-2.2.6-013243?style=flat-square&amp;logo=numpy&amp;logoColor=white"></a>
  <a href="docs/ALGORITHM.md"><img alt="Training-Free" src="https://img.shields.io/badge/Training-Free-16825D?style=flat-square"></a>
  <a href="LICENSE"><img alt="Apache 2.0 License" src="https://img.shields.io/badge/License-Apache_2.0-6756A3?style=flat-square"></a>
</p>
<p align="center">
  <a href="#gc-overview">Overview</a> · <a href="#gc-architecture">Architecture</a> · <a href="#gc-models">Models</a> · <a href="#gc-quick-start">Quick Start</a> · <a href="#gc-reproduction">Reproduction</a> · <a href="#gc-benchmark">Benchmark</a>
</p>

<a name="gc-overview"></a>

## 🚀 Overview

**Can two compact encoders outperform an 8-billion-parameter model while using less GPU memory and answering queries faster?**

We introduce **GraphCouple**, a training-free reranking method that lets two frozen vision-language encoders work together. Each encoder finds images similar to a candidate in its own embedding space. GraphCouple uses both sets of neighbors to refine the fused ranking, with no fine-tuning or additional learnable parameters.

On **PhotoBench English**, GraphCouple pairs **FG-CLIP2 Large** with **PE-Core-L14** and outperforms **Qwen3-VL-Embedding-8B** on all four measures below.

<div align="center">
  <table>
    <thead>
      <tr><th align="center">🎯 Stronger</th><th align="center">📦 Smaller</th><th align="center">💾 Less GPU Memory</th><th align="center">⚡ Faster</th></tr>
    </thead>
    <tbody>
      <tr><td align="center"><strong>+8.52 pp</strong><br><sub>mAP@R</sub></td><td align="center"><strong>−80.75%</strong><br><sub>Parameters</sub></td><td align="center"><strong>−61.43%</strong><br><sub>Peak query memory</sub></td><td align="center"><strong>−47.36%</strong><br><sub>Mean query latency</sub></td></tr>
    </tbody>
  </table>
</div>

<p align="center">
  <a href="assets/images/figure-1-en.png"><img src="assets/images/figure-1-en.png" width="680" alt="Figure 1. GraphCouple vs. Qwen3-VL-Embedding-8B on PhotoBench English. Parameters 1.568B vs. 8.145B, peak query memory 5.858 vs. 15.188 GiB, mean latency 12.93 vs. 24.57 ms, mAP@R 47.41% vs. 38.89%."></a>
</p>
<p align="center">
  <em>Figure 1 · PhotoBench English · NVIDIA GeForce RTX 4090 D (24 GB)<br>FG-CLIP2 Large (75%) + PE-Core-L14 (25%)</em>
</p>

With just **1.568B parameters**, the pair achieves **47.41% mAP@R** at **12.93 ms** per query, with **5.858 GiB** of peak GPU memory during querying.

How much does reranking contribute? Keeping the same encoders and weights, GraphCouple raises mAP@R from **45.97%** with direct fusion to **47.41%**, a gain of **1.44 percentage points**. [See the paired results](data/results/gt_cells.csv).

## ✨ Highlights

- **Stronger retrieval** — Use image neighborhoods from both encoders to refine the ranking.
- **Compact models** — Pair two small encoders to compete with much larger models.
- **Training-free** — Keep both encoders frozen and add no learnable parameters.
- **Flexible pairing** — Combine encoders with different embedding dimensions.
- **Easy integration** — Add reranking directly after score fusion.
- **CPU reranking** — Build graphs and coordinate scores on CPU using precomputed embeddings.

<a name="gc-architecture"></a>

## 🧩 Architecture

<p align="center">
  <a href="assets/images/architecture.png"><img src="assets/images/architecture.png" alt="GraphCouple architecture. Offline image indexes feed two retrieval branches. Their candidate sets are joined, the two graphs are coupled by image identity, and the final list is reranked within a bounded window."></a>
</p>

**GraphCouple architecture.** Each encoder first indexes the gallery in its own space. At query time, GraphCouple takes the union of both candidate lists, builds a mutual-nearest-neighbor graph in each space, and couples scores for the same image. The resulting scores refine a bounded part of the fused ranking while preserving the first result.

<a name="gc-models"></a>

## 📦 Datasets and Models

| Dataset | Evaluation split | Official sources |
| --- | --- | --- |
| Extended COCO Validation Caption (Ext-COCO) | 5,000 gallery images and 1,332 English queries | [Extended caption annotations](https://github.com/naver-ai/eccv-caption#download-the-full-data) · [COCO 2014 images and captions](https://cocodataset.org/#download) |
| PhotoBench | Public validation set with 270 scored queries per language (Chinese and English) across three albums | [Dataset project and image downloads](https://github.com/LaVieEnRose365/PhotoBench) · [Queries and annotations](https://huggingface.co/datasets/SorrowTea/PhotoBench) |

The model IDs match the experiment roster. Six compact encoders (S02, S07, S08, S09, S14 and S16) form the 15 evaluated pairs. The model links are for rebuilding from raw data. The bundled example and CPU replay from an existing cache run without downloading weights. Checkpoint revisions and runtime versions are recorded in the [encoder roster](data/metadata/encoders.json).

<details>
<summary>Compact encoders (18)</summary>

| ID | Encoder | Weights |
| --- | --- | --- |
| S01 | Apple MobileCLIP2-S0 OpenCLIP | [timm/MobileCLIP2-S0-OpenCLIP](https://huggingface.co/timm/MobileCLIP2-S0-OpenCLIP/tree/095906d28bf54d7584dc411e8ffe448f34289e05) |
| S02 | Apple MobileCLIP2-S2 OpenCLIP | [timm/MobileCLIP2-S2-OpenCLIP](https://huggingface.co/timm/MobileCLIP2-S2-OpenCLIP/tree/ac6b37c8fc40b62b623d09ed228a6f0c9bc29fe6) |
| S05 | OpenAI CLIP ViT-B/16 | [ViT-B-16.pt](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) · [OpenAI CLIP](https://github.com/openai/CLIP/blob/main/clip/clip.py) |
| S06 | OpenCLIP ViT-B/16 LAION2B | [laion/CLIP-ViT-B-16-laion2B-s34B-b88K](https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K/tree/7288da5a0d6f0b51c4a2b27c624837a9236d0112) |
| S07 | Chinese-CLIP ViT-B/16 | [OFA-Sys/chinese-clip-vit-base-patch16](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16/tree/36e679e65c2a2fead755ae21162091293ad37834) |
| S08 | FG-CLIP2 Base | [qihoo360/fg-clip2-base](https://huggingface.co/qihoo360/fg-clip2-base/tree/430fbc8a912c86fd4de601381b6245a0edab22f0) |
| S09 | Google EmbeddingGemma 2 (historical image–text configuration) | [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2/tree/914f7f89142e33e77833254d9c9b90c3cef7303b) |
| S10 | SigLIP 2 Base Patch16-256 | [google/siglip2-base-patch16-256](https://huggingface.co/google/siglip2-base-patch16-256/tree/3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab) |
| S11 | SigLIP 2 Base NaFlex | [google/siglip2-base-patch16-naflex](https://huggingface.co/google/siglip2-base-patch16-naflex/tree/b53b807d3a2d5e2b3911292f2d69e5341cdc064c) |
| S12 | MetaCLIP 2 S16 Worldwide | [Model card](https://huggingface.co/facebook/metaclip-2-worldwide-s16) · [Original checkpoint](https://github.com/facebookresearch/MetaCLIP#pre-trained-models) (historical revision unverified) |
| S13 | Meta PE-Core-B16-224 | [facebook/PE-Core-B16-224](https://huggingface.co/facebook/PE-Core-B16-224/tree/a16450b46fef32363459920c2685a1b4ef13dcd9) |
| S14 | Meta PE-Core-L14-336 | [facebook/PE-Core-L14-336](https://huggingface.co/facebook/PE-Core-L14-336/tree/bafb0f76541d399057e980a25947f67acec76575) |
| S15 | Jina CLIP v2 | [jinaai/jina-clip-v2](https://huggingface.co/jinaai/jina-clip-v2/tree/e10d47f5691d0454a0fb5d13f46f2199b74cb436) |
| S16 | FG-CLIP2 Large | [qihoo360/fg-clip2-large](https://huggingface.co/qihoo360/fg-clip2-large/tree/4d1d5dc35c716902f07c172dbfc23b82a7bc6bf3) |
| S17 | Jina Embeddings v5 Omni Nano (native retrieval adapter) | [jinaai/jina-embeddings-v5-omni-nano](https://huggingface.co/jinaai/jina-embeddings-v5-omni-nano/tree/009e0d09a98a82227526e8c5aa7b0aa282e36163) |
| S18 | SigLIP 2 So400m Patch14-384 | [google/siglip2-so400m-patch14-384](https://huggingface.co/google/siglip2-so400m-patch14-384/tree/e8e487298228002f3d8a82e0cd5c8ea9c567f57f) |
| S19 | Jina Embeddings v5 Omni Small (native retrieval adapter) | [jinaai/jina-embeddings-v5-omni-small](https://huggingface.co/jinaai/jina-embeddings-v5-omni-small/tree/5c54692f22e186fc12ea38a9193e3ff9e1cda2a3) |
| S20 | NVIDIA Llama Nemotron Embed VL 1B v2 | [nvidia/llama-nemotron-embed-vl-1b-v2](https://huggingface.co/nvidia/llama-nemotron-embed-vl-1b-v2/tree/582e3bf72aee355e3c59ed89de53543c5b0657ee) |

</details>

<details>
<summary>Larger encoders (11)</summary>

| ID | Encoder | Weights |
| --- | --- | --- |
| B01 | Qwen3-VL-Embedding-2B | [Qwen/Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/tree/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda) |
| B02 | WeMM-Embedding-2B | [tencent/WeMM-Embedding-2B](https://huggingface.co/tencent/WeMM-Embedding-2B/tree/bbd6cd4bf52cfc6716f752a2df80b2706720bd95) |
| B03 | Ovis-VL-Embedding-2B | [ATH-MaaS/Ovis-VL-Embedding-2B](https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-2B/tree/ed955cc01f2d979202080f2ef2025a2a19c50b7e) |
| B04 | GME-Qwen2-VL-2B-Instruct | [Alibaba-NLP/gme-Qwen2-VL-2B-Instruct](https://huggingface.co/Alibaba-NLP/gme-Qwen2-VL-2B-Instruct/tree/9cfa6413f704a7c1cf5064d240748e10c876b286) |
| B05 | VLM2Vec-V2.0 (Qwen2-VL-2B + DoRA) | [VLM2Vec/VLM2Vec-V2.0](https://huggingface.co/VLM2Vec/VLM2Vec-V2.0/tree/e39ff079b8275ef876d3656da8c0bddbff3c4dde) · [Base model](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) |
| B06 | Meta PE-Core-G14-448 | [facebook/PE-Core-G14-448](https://huggingface.co/facebook/PE-Core-G14-448/tree/a6046680086f67d1f24d4b465a240de0578dfc0b) |
| B07 | Qwen3-VL-Embedding-8B | [Qwen/Qwen3-VL-Embedding-8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B/tree/2c4565515e0f265c6511776e7193b22c0968ddc7) |
| B08 | RzenEmbed-v2-7B | [qihoo360/RzenEmbed](https://huggingface.co/qihoo360/RzenEmbed/tree/ea95c339008f9639420fcb33ba2ba606ea94be78) |
| B09 | WeMM-Embedding-4B | [tencent/WeMM-Embedding-4B](https://huggingface.co/tencent/WeMM-Embedding-4B/tree/41a4fafdd26252ddff05c025413af7e61e26f08e) |
| B10 | Ovis-Omni-Embedding-3B (full Thinker) | [ATH-MaaS/Ovis-Omni-Embedding-3B](https://huggingface.co/ATH-MaaS/Ovis-Omni-Embedding-3B/tree/9726d1ad56420a07ba745aafaf5d7030963cda4e) |
| B11 | UniME-V2 Qwen2-VL-2B (embedding) | [TianchengGu/UniME-V2-Qwen2VL-2B](https://huggingface.co/TianchengGu/UniME-V2-Qwen2VL-2B/tree/29f0ce56e052985452a5fbe379760038badcecab) |

</details>

<a name="gc-install"></a>

## 🛠️ Installation

### Paper environment

We measured GPU memory and latency on **one NVIDIA GeForce RTX 4090 D with 24 GB of VRAM**. Both encoders of each pair stayed on the same GPU. In Figure 1, FG-CLIP2 Large and PE-Core-L14 together peaked at **5.858 GiB** during querying, compared with **15.188 GiB** for Qwen3-VL-Embedding-8B.

| Stage | Reference environment |
| --- | --- |
| Encoder inference | PyTorch 2.10.0+cu128 (CUDA 12.8 build) · [Per-model versions](data/metadata/encoders.json) |
| CPU replay | Python 3.10.20 · NumPy 2.2.6 |

### Local setup

The core algorithm and index replay both run on CPU without a GPU or PyTorch.

For a manual run, use **Python 3.10+** and install **NumPy 2.2.6** from the repository root. Jump to [Quick Start](#gc-quick-start) to run the example yourself or delegate setup to an agent.

```sh
python -m pip install -r requirements.txt
```

| Route | Start with | What you get |
| --- | --- | --- |
| [1. Reuse existing indexes](#gc-index) | CPU, authorized cache and labels | Recompute rankings and metrics without downloading models |
| [2. Rebuild from images and text](#gc-raw) | Datasets, annotations, weights and an encoder environment | Build indexes, encode queries, retrieve and evaluate |
| [3. Run the core algorithm](#gc-core) | CPU and NumPy | Try GraphCouple on a built-in example or your own embeddings |

See the [reproduction guide](docs/REPRODUCE.md) for input formats and setup.

<a name="gc-quick-start"></a>

## ⚡ Quick Start

### Run it yourself

Try a four-image gallery on your CPU. We recommend Python 3.10–3.12 and NumPy. The example includes its own inputs, so you can skip model downloads, datasets, and GPU setup.

**1. Get the code.** If you already have a checkout, open a terminal at the repository root and skip to step 2.

```sh
git clone https://github.com/WejeanLin/GraphCouple.git GraphCouple
cd GraphCouple
```

**2. Install and run.** In a Python environment of your choice, run the following commands. If you already installed the dependencies, run just the last line.

```sh
python -m pip install -r requirements.txt
python -m graphcouple.quickstart
```

**3. Check the output.**

```text
GraphCouple [1, 0, 2, 3]
RRF [0, 1, 2, 3]
A75 [1, 0, 2, 3]
GraphCouple mAP@R: 1.0
```

The numbers are zero-based image indices. GraphCouple ranks the second image first. RRF uses ranks, and A75 gives encoder A 75% of the score weight. The score of 1.0 applies only to this example.

**Next steps** · [Replay a cache](#gc-index) · [Build from images and text](#gc-raw) · [Rerank your own gallery](#gc-core)

### Optional · Run with an agent

Give an agent with terminal and repository access the [agent guide](docs/AGENT.md) or copy the prompt below. Include any local cache or dataset paths you already have.

> Read https://github.com/WejeanLin/GraphCouple/blob/main/docs/AGENT.md and follow it in the repository. Check my Python environment, hardware and available inputs. Choose the most complete feasible route and a suitable encoder pair. Run the experiment, compare fresh results with the reference values and report the exact coverage, differences and missing inputs.

For a specific target, append **“Verify Figure 1 accuracy on PhotoBench English with P03”** or **“Check P08 on Ext-COCO.”** A cache is required for index replay and is supplied separately. With only the repository, the agent can run the core example, tests and archive check.

<a name="gc-reproduction"></a>

## 🔬 Reproduction

Compare your results with [Table 1 pairs](data/results/table1_pairs.csv), [Table 1 single encoders](data/results/table1_singles.csv), and [Table 2](data/results/table2.csv).

<a name="gc-index"></a>

### 1. Reuse existing indexes on CPU

```sh
python -m reproduce.replay --cache /path/to/cache --check-only
python -m reproduce.replay --cache /path/to/cache
```

This route reuses existing gallery indexes and regenerates the rankings and metrics. It needs neither image encoding nor model downloads. The default uses saved scores for the closest match to the archived results. Add `--scores-from-index` to both commands to recompute the scores from gallery and query vectors. Each replay writes results and a verification report to a new directory under `runs/`. See the [cache layout and verification guide](docs/REPRODUCE.md#clean-replay-with-existing-indexes).

> **Full replay** requires a separately supplied cache. A previous full replay matched all 185 main-table entries. Two P11 metrics outside the main tables differed from the archive by about 0.000108 percentage points, exceeding the strict tolerance. In this case the command exits with code 1. Check the output directory’s `verification.json` for table differences and unrounded metric differences separately.

If you have an authorized P08 archive, extract it to replay the six Ext-COCO table cells on CPU. The archive includes both saved scores and vectors. See the [portable P08 cache guide](docs/REPRODUCE.md#portable-p08-cache) for the checksums, commands and expected results.

<a name="gc-raw"></a>

### 2. Rebuild from images and text

To rebuild indexes for all 29 encoders, supply the raw datasets, evaluation manifests, model weights and compatible encoder loaders separately. Follow the [full setup guide](docs/REPRODUCE.md#rebuild-the-complete-paper-cache-from-images-and-text). For an authorized copy of the historical loader, set `GRAPHCOUPLE_OFFICIAL_REPO`. For your own loader, append `--adapter my_encoders:load` to the command below, substituting your module and function name. Run from the repository root.

```sh
python -m reproduce.rebuild --full /path/to/raw-inputs
```

The workflow encodes the images and queries, builds a fresh cache, and runs retrieval and evaluation. The new cache and results are saved under `runs/`. Re-encoding can shift scores and rankings across environments. The [small Ext-COCO example](docs/REPRODUCE.md#start-from-original-images-and-text) exercises the same stages before a full run.

<a name="gc-core"></a>

### 3. Use the core algorithm

To rerank your own gallery, pass cosine scores and unit-normalized image embeddings from both encoders in the same gallery order.

```python
from graphcouple import rank

order = rank(scores_a, scores_b, images_a, images_b, weight=0.5, image_ids=image_ids)
```

The result is a permutation of zero-based gallery indices. See the [algorithm guide](docs/ALGORITHM.md).

<a name="gc-benchmark"></a>

## 📊 Benchmark

**Paper protocol.** On the RTX 4090 D (24 GB), we warmed up with 8 queries, then timed one query at a time with GPU synchronization. Timing ran from text preprocessing through final ranking and excluded model loading and indexing. We timed 1,332 Ext-COCO queries and all 1,187 PhotoBench queries per language, including queries outside the scored subset. For PhotoBench, we report the highest peak memory across the three albums.

**Run locally.** Measure one encoder or a pair without the original lab loader. The local example uses different encoders from Figure 1. Hardware, model choice and concurrent workloads can affect the results.

```sh
python -m reproduce.benchmark
python -m pip install -e ".[smoke]"
python -m reproduce.benchmark --local /path/to/inputs --device cuda --weight 0.75
```

The first command uses synthetic CPU inputs to check the timer. CPU memory fields are `null`. For a real run, use a CUDA build of PyTorch and put a local [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) snapshot in `inputs/clip/`, JPEG or PNG files in `inputs/images/`, and one UTF-8 query per line in `inputs/queries.txt`. Add a [MobileCLIP2-S2](https://huggingface.co/timm/MobileCLIP2-S2-OpenCLIP) snapshot in `inputs/mobileclip/` to compare direct fusion and GraphCouple. Omit `--device cuda` for CPU timing.

The script builds a temporary gallery, then reuses it in separate processes. Each timed query includes text encoding, scoring, and ranking after eight warm-ups. CUDA peaks measure PyTorch allocations in GiB during the full run (including indexing) or queries alone (including resident models). Pair weights default to 50% each.

For other encoders, replace `--local /path/to/inputs` with `--factory my_module:build --full`. Supply `build(device, build_index)` returning query strings and one or two `(gallery, encode_text)` pairs. Save the gallery when building and reload it otherwise. Use row-aligned, unit-normalized NumPy galleries and one vector per text.

**Reading the results.** For a pair, `extra_ms` is the mean query time with GraphCouple minus that of direct fusion at the same weight. `extra_peak_bytes` is the difference in peak query memory. Use `--gc-first` to check whether the order of the runs affects the measurements.

<a name="gc-layout"></a>

## 📁 Repository Layout

```text
.
├── assets/                         # Paper figures displayed in both READMEs
│   └── images/                     # English versions of the two figures
│       ├── architecture.png        # GraphCouple indexing, retrieval, and reranking diagram
│       └── figure-1-en.png         # Figure 1, PhotoBench English quality, size, GPU memory and latency
├── data/                           # Experiment metadata and reference results
│   ├── metadata/                   # Inputs that define the evaluation protocol
│   │   ├── encoders.json           # 29 encoders, checkpoint revisions, and runtime settings
│   │   └── pairs.csv               # The 15 encoder pairs and their fixed A/B order
│   └── results/                    # Archived metrics and exact table references
│       ├── gt_cells.csv            # Direct-fusion and GraphCouple metrics by pair, weight, and setting
│       ├── rrf_reference.csv       # Archived RRF metrics for each pair and evaluation scope
│       ├── singles.csv             # Archived retrieval metrics for the 29 single encoders
│       ├── table1_pairs.csv        # Paper Table 1, paired methods and reported metrics
│       ├── table1_singles.csv      # Paper Table 1, reported single-encoder results
│       ├── table2.csv              # Paper Table 2, means, gains, and counts of improved pairs
│       └── table_s4_intervals.csv  # Archived paired query-level confidence intervals
├── docs/                           # Algorithm, reproduction, and verification documentation
│   ├── AGENT.md                    # Agent instructions for environment, pair selection and verification
│   ├── ALGORITHM.md                # GraphCouple API, equations, defaults, and edge cases
│   └── REPRODUCE.md                # Setup, commands, and expected outputs for reproduction
├── graphcouple/                    # Reusable NumPy algorithm and metrics
│   ├── __init__.py                 # Public Python API exported by graphcouple
│   ├── core.py                     # GraphCouple, RRF, and equal or weighted score fusion
│   ├── metrics.py                  # mAP@R, R-precision, Recall, Hit, and nDCG
│   └── quickstart.py               # Runnable example with a small synthetic gallery
├── reproduce/                      # CLI entry points and paper replication utilities
│   ├── __init__.py                 # Marks reproduce as a Python package
│   ├── adapters.py                 # Bridge to the historical encoder loaders for full rebuilds
│   ├── audit.py                    # Checks the paper tables against the archived CSVs
│   ├── benchmark.py                # Measure full and query peaks, latency and reranking overhead
│   ├── cache.py                    # Reads caches and labels and aligns the two encoder outputs
│   ├── cache_builder.py            # Encodes prepared inputs and writes vectors, scores, and index files
│   ├── intervals.py                # Compute paired query-level confidence intervals
│   ├── preflight.py                # Checks cache files, labels, and encoder alignment before replay
│   ├── raw_smoke.py                # Runs a small Ext-COCO example from original images and captions
│   ├── rebuild.py                  # CLI for the raw-data example and full rebuilding
│   ├── replay.py                   # CLI for CPU replay using existing scores or indexes
│   └── reproduction.py             # Runs rankings and evaluation, writes tables, and checks results
├── tests/                          # Automated checks for the algorithm and reproduction tools
│   └── test_release.py             # Tests ranking, metrics, cache handling, and replay verification
├── .gitattributes                  # Keeps reference CSV checksums stable across platforms
├── .gitignore                      # Git exclusion rules for local inputs, outputs, and manuscript files
├── CITATION.cff                    # Software citation metadata for GitHub
├── LICENSE                         # Apache 2.0 source code license
├── README.md                       # English project homepage
├── README-CN.md                    # Simplified Chinese project homepage
├── pyproject.toml                  # Package metadata, optional dependencies, and CLI entry points
└── requirements.txt                # Pinned NumPy version used for archive checks
```

Git ignores local inputs in `private-inputs/`, generated runs in `runs/`, and manuscript files in `paper/`.

## 📖 Citation

If you find GraphCouple useful in your research, please consider [citing our work](CITATION.cff).

## 📄 License

This project is licensed under the [Apache 2.0 License](LICENSE).
