<a name="graphcouple"></a>
<h1 align="center">GraphCouple</h1>
<h1 align="center">更强　更小　更快</h1>
<p align="center"><strong>面向文本到图像检索的免训练双图协作重排方法</strong></p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong>
</p>
<p align="center">
  <img alt="arXiv 链接待更新" src="https://img.shields.io/badge/arXiv-coming_soon-B31B1B?style=flat-square">
  <a href="#gc-install"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white"></a>
  <a href="requirements.txt"><img alt="NumPy 2.2.6" src="https://img.shields.io/badge/NumPy-2.2.6-013243?style=flat-square&amp;logo=numpy&amp;logoColor=white"></a>
  <a href="docs/ALGORITHM.md"><img alt="无需训练" src="https://img.shields.io/badge/Training-Free-16825D?style=flat-square"></a>
  <a href="LICENSE"><img alt="Apache 2.0 许可证" src="https://img.shields.io/badge/License-Apache_2.0-6756A3?style=flat-square"></a>
</p>
<p align="center">
  <a href="#gc-overview">项目简介</a> · <a href="#gc-architecture">算法架构</a> · <a href="#gc-models">数据集与模型</a> · <a href="#gc-quick-start">快速开始</a> · <a href="#gc-reproduction">实验复现</a> · <a href="#gc-benchmark">性能测量</a>
</p>

<a name="gc-overview"></a>

## 🚀 项目简介

**两个紧凑编码器，能否用更少的显存、更短的查询时间，超越一个拥有 80 亿参数的嵌入模型？**

我们提出 **GraphCouple**，一种让两个冻结的视觉语言编码器协同工作的免训练重排方法。对于同一张候选图片，两个编码器各自在自己的嵌入空间中找出相似图片。GraphCouple 综合两组邻域信息，进一步改善融合后的排序，无需微调或引入额外的可学习参数。

在 **PhotoBench 英文查询**上，GraphCouple 结合 **FG-CLIP2 Large** 与 **PE-Core-L14**，在以下四个维度上均优于 **Qwen3-VL-Embedding-8B**。

<div align="center">
  <table>
    <thead>
      <tr><th align="center">🎯 更强</th><th align="center">📦 更小</th><th align="center">💾 更省显存</th><th align="center">⚡ 更快</th></tr>
    </thead>
    <tbody>
      <tr><td align="center"><strong>+8.52 个百分点</strong><br><sub>检索平均精度</sub></td><td align="center"><strong>−80.75%</strong><br><sub>参数量</sub></td><td align="center"><strong>−61.43%</strong><br><sub>查询峰值显存</sub></td><td align="center"><strong>−47.36%</strong><br><sub>平均查询耗时</sub></td></tr>
    </tbody>
  </table>
</div>

<p align="center">
  <a href="assets/images/figure-1-en.png"><img src="assets/images/figure-1-en.png" width="680" alt="图 1。PhotoBench 英文查询上，GraphCouple 与 Qwen3-VL-Embedding-8B 的参数量分别为 15.68 亿和 81.45 亿，查询峰值显存为 5.858 和 15.188 GiB，平均耗时为 12.93 和 24.57 毫秒，mAP@R 为 47.41% 和 38.89%。"></a>
</p>
<p align="center">
  <em>图 1 · PhotoBench 英文查询 · NVIDIA GeForce RTX 4090 D (24 GB)<br>FG-CLIP2 Large (75%) + PE-Core-L14 (25%)</em>
</p>

两款编码器合计仅 **15.68 亿参数**，mAP@R 达到 **47.41%**，平均每条查询耗时 **12.93 毫秒**，查询峰值显存为 **5.858 GiB**。

图重排本身带来了多少提升？固定同一对编码器和融合权重，直接融合的 mAP@R 为 **45.97%**，加入 GraphCouple 后达到 **47.41%**，提高 **1.44 个百分点**。[查看配对实验结果](data/results/gt_cells.csv)。

## ✨ 核心优势

- **更强的检索能力** —— 利用两个编码器各自的图片邻域改善排序。
- **更紧凑的模型配置** —— 让两款小模型通过协作与更大规模的模型竞争。
- **无需训练** —— 两个编码器均保持冻结，无需增加可学习参数。
- **跨模型兼容** —— 支持嵌入维度不同的编码器配对。
- **即插即用** —— 直接接入已有的分数融合流程。
- **支持 CPU 重排** —— 使用预先计算的嵌入向量，在 CPU 上完成建图与分数协调。

<a name="gc-architecture"></a>

## 🧩 算法架构

<p align="center">
  <a href="assets/images/architecture.png"><img src="assets/images/architecture.png" alt="GraphCouple 架构。两路检索分别使用离线图像索引，合并候选集合后，通过同图对应耦合两张图，在指定的名次区间内重排。"></a>
</p>

**GraphCouple 架构。** 两个编码器先在各自的空间为图库建索引。收到查询后，GraphCouple 合并两路候选，在各自的空间建立互惠近邻图，并协调同一张图片在两张图中的分数。得到的分数用于重排融合排序中的指定名次，首位保持不变。

<a name="gc-models"></a>

## 📦 数据集与模型

| 数据集 | 评测划分 | 官方来源 |
| --- | --- | --- |
| Extended COCO Validation Caption（Ext-COCO） | 5,000 张图库图片，1,332 条英文查询 | [扩展描述标注](https://github.com/naver-ai/eccv-caption#download-the-full-data) · [COCO 2014 图片及描述标注](https://cocodataset.org/#download) |
| PhotoBench | 公开验证集包含三个相册，中文和英文各有 270 条纳入计分的查询 | [数据集项目及图片下载](https://github.com/LaVieEnRose365/PhotoBench) · [查询与标注](https://huggingface.co/datasets/SorrowTea/PhotoBench) |

模型编号与实验清单一致。S02、S07、S08、S09、S14 和 S16 这 6 个紧凑编码器组成了评测中的 15 对组合。以下模型链接用于从原始数据重建实验。仓库自带的示例和使用已有缓存的 CPU 复算都无需下载模型。权重版本及运行环境见[编码器清单](data/metadata/encoders.json)。

<details>
<summary>紧凑编码器（18 个）</summary>

| 编号 | 编码器 | 权重下载 |
| --- | --- | --- |
| S01 | Apple MobileCLIP2-S0 OpenCLIP | [timm/MobileCLIP2-S0-OpenCLIP](https://huggingface.co/timm/MobileCLIP2-S0-OpenCLIP/tree/095906d28bf54d7584dc411e8ffe448f34289e05) |
| S02 | Apple MobileCLIP2-S2 OpenCLIP | [timm/MobileCLIP2-S2-OpenCLIP](https://huggingface.co/timm/MobileCLIP2-S2-OpenCLIP/tree/ac6b37c8fc40b62b623d09ed228a6f0c9bc29fe6) |
| S05 | OpenAI CLIP ViT-B/16 | [ViT-B-16.pt](https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt) · [OpenAI CLIP](https://github.com/openai/CLIP/blob/main/clip/clip.py) |
| S06 | OpenCLIP ViT-B/16 LAION2B | [laion/CLIP-ViT-B-16-laion2B-s34B-b88K](https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K/tree/7288da5a0d6f0b51c4a2b27c624837a9236d0112) |
| S07 | Chinese-CLIP ViT-B/16 | [OFA-Sys/chinese-clip-vit-base-patch16](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16/tree/36e679e65c2a2fead755ae21162091293ad37834) |
| S08 | FG-CLIP2 Base | [qihoo360/fg-clip2-base](https://huggingface.co/qihoo360/fg-clip2-base/tree/430fbc8a912c86fd4de601381b6245a0edab22f0) |
| S09 | Google EmbeddingGemma 2（历史图文配置） | [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2/tree/914f7f89142e33e77833254d9c9b90c3cef7303b) |
| S10 | SigLIP 2 Base Patch16-256 | [google/siglip2-base-patch16-256](https://huggingface.co/google/siglip2-base-patch16-256/tree/3f9f96cb90da5dbc758b01813f2f6f1aee24c1ab) |
| S11 | SigLIP 2 Base NaFlex | [google/siglip2-base-patch16-naflex](https://huggingface.co/google/siglip2-base-patch16-naflex/tree/b53b807d3a2d5e2b3911292f2d69e5341cdc064c) |
| S12 | MetaCLIP 2 S16 Worldwide | [模型卡](https://huggingface.co/facebook/metaclip-2-worldwide-s16) · [原版权重](https://github.com/facebookresearch/MetaCLIP#pre-trained-models)（历史版本未核实） |
| S13 | Meta PE-Core-B16-224 | [facebook/PE-Core-B16-224](https://huggingface.co/facebook/PE-Core-B16-224/tree/a16450b46fef32363459920c2685a1b4ef13dcd9) |
| S14 | Meta PE-Core-L14-336 | [facebook/PE-Core-L14-336](https://huggingface.co/facebook/PE-Core-L14-336/tree/bafb0f76541d399057e980a25947f67acec76575) |
| S15 | Jina CLIP v2 | [jinaai/jina-clip-v2](https://huggingface.co/jinaai/jina-clip-v2/tree/e10d47f5691d0454a0fb5d13f46f2199b74cb436) |
| S16 | FG-CLIP2 Large | [qihoo360/fg-clip2-large](https://huggingface.co/qihoo360/fg-clip2-large/tree/4d1d5dc35c716902f07c172dbfc23b82a7bc6bf3) |
| S17 | Jina Embeddings v5 Omni Nano（原生检索适配器） | [jinaai/jina-embeddings-v5-omni-nano](https://huggingface.co/jinaai/jina-embeddings-v5-omni-nano/tree/009e0d09a98a82227526e8c5aa7b0aa282e36163) |
| S18 | SigLIP 2 So400m Patch14-384 | [google/siglip2-so400m-patch14-384](https://huggingface.co/google/siglip2-so400m-patch14-384/tree/e8e487298228002f3d8a82e0cd5c8ea9c567f57f) |
| S19 | Jina Embeddings v5 Omni Small（原生检索适配器） | [jinaai/jina-embeddings-v5-omni-small](https://huggingface.co/jinaai/jina-embeddings-v5-omni-small/tree/5c54692f22e186fc12ea38a9193e3ff9e1cda2a3) |
| S20 | NVIDIA Llama Nemotron Embed VL 1B v2 | [nvidia/llama-nemotron-embed-vl-1b-v2](https://huggingface.co/nvidia/llama-nemotron-embed-vl-1b-v2/tree/582e3bf72aee355e3c59ed89de53543c5b0657ee) |

</details>

<details>
<summary>较大编码器（11 个）</summary>

| 编号 | 编码器 | 权重下载 |
| --- | --- | --- |
| B01 | Qwen3-VL-Embedding-2B | [Qwen/Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B/tree/9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda) |
| B02 | WeMM-Embedding-2B | [tencent/WeMM-Embedding-2B](https://huggingface.co/tencent/WeMM-Embedding-2B/tree/bbd6cd4bf52cfc6716f752a2df80b2706720bd95) |
| B03 | Ovis-VL-Embedding-2B | [ATH-MaaS/Ovis-VL-Embedding-2B](https://huggingface.co/ATH-MaaS/Ovis-VL-Embedding-2B/tree/ed955cc01f2d979202080f2ef2025a2a19c50b7e) |
| B04 | GME-Qwen2-VL-2B-Instruct | [Alibaba-NLP/gme-Qwen2-VL-2B-Instruct](https://huggingface.co/Alibaba-NLP/gme-Qwen2-VL-2B-Instruct/tree/9cfa6413f704a7c1cf5064d240748e10c876b286) |
| B05 | VLM2Vec-V2.0（Qwen2-VL-2B + DoRA） | [VLM2Vec/VLM2Vec-V2.0](https://huggingface.co/VLM2Vec/VLM2Vec-V2.0/tree/e39ff079b8275ef876d3656da8c0bddbff3c4dde) · [底座模型](https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct) |
| B06 | Meta PE-Core-G14-448 | [facebook/PE-Core-G14-448](https://huggingface.co/facebook/PE-Core-G14-448/tree/a6046680086f67d1f24d4b465a240de0578dfc0b) |
| B07 | Qwen3-VL-Embedding-8B | [Qwen/Qwen3-VL-Embedding-8B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B/tree/2c4565515e0f265c6511776e7193b22c0968ddc7) |
| B08 | RzenEmbed-v2-7B | [qihoo360/RzenEmbed](https://huggingface.co/qihoo360/RzenEmbed/tree/ea95c339008f9639420fcb33ba2ba606ea94be78) |
| B09 | WeMM-Embedding-4B | [tencent/WeMM-Embedding-4B](https://huggingface.co/tencent/WeMM-Embedding-4B/tree/41a4fafdd26252ddff05c025413af7e61e26f08e) |
| B10 | Ovis-Omni-Embedding-3B（完整 Thinker） | [ATH-MaaS/Ovis-Omni-Embedding-3B](https://huggingface.co/ATH-MaaS/Ovis-Omni-Embedding-3B/tree/9726d1ad56420a07ba745aafaf5d7030963cda4e) |
| B11 | UniME-V2 Qwen2-VL-2B（向量版） | [TianchengGu/UniME-V2-Qwen2VL-2B](https://huggingface.co/TianchengGu/UniME-V2-Qwen2VL-2B/tree/29f0ce56e052985452a5fbe379760038badcecab) |

</details>

<a name="gc-install"></a>

## 🛠️ 环境配置

### 论文实验环境

论文中的显存和耗时均在单张 **NVIDIA GeForce RTX 4090 D**（24 GB 显存）上测得。双模型实验中，两个编码器同时驻留在同一张显卡上。图 1 中，FG-CLIP2 Large 与 PE-Core-L14 合计占用的查询峰值显存为 **5.858 GiB**，Qwen3-VL-Embedding-8B 为 **15.188 GiB**。

| 实验阶段 | 参考环境 |
| --- | --- |
| 编码器推理 | PyTorch 2.10.0+cu128（CUDA 12.8 构建版本） · [各模型依赖版本](data/metadata/encoders.json) |
| CPU 复算 | Python 3.10.20 · NumPy 2.2.6 |

### 本地配置

核心算法和已有索引复算都可以在 CPU 上运行，无需显卡或 PyTorch。

手动运行时，请使用 **Python 3.10 或以上版本**，在仓库根目录安装 **NumPy 2.2.6**。可直接跳到[快速开始](#gc-quick-start)，手动运行示例或交给 Agent 配置环境。

```sh
python -m pip install -r requirements.txt
```

| 方式 | 需要准备 | 能得到什么 |
| --- | --- | --- |
| [1. 复用已有索引](#gc-index) | CPU、获授权的缓存和评测标注 | 重新计算排序和指标，无需下载模型 |
| [2. 从图片和文本重建](#gc-raw) | 数据集、标注、权重和编码环境 | 建立索引、编码查询、执行检索与评测 |
| [3. 直接使用核心算法](#gc-core) | CPU 和 NumPy | 运行内置示例，或接入自己的向量 |

输入格式和环境配置详见[复现指南](docs/REPRODUCE.md)。

<a name="gc-quick-start"></a>

## ⚡ 快速开始

### 自己运行

先在 CPU 上跑一个只有 4 张图片的示例。建议使用 Python 3.10–3.12 和 NumPy。示例自带输入，无需下载模型、数据集或配置 GPU。

**1. 获取代码。** 如果本地已有项目，直接在仓库根目录打开终端，跳到第 2 步。

```sh
git clone https://github.com/WejeanLin/GraphCouple.git GraphCouple
cd GraphCouple
```

**2. 安装并运行。** 在选好的 Python 环境中执行以下命令。如果已安装依赖，只需执行最后一行。

```sh
python -m pip install -r requirements.txt
python -m graphcouple.quickstart
```

**3. 核对输出。**

```text
GraphCouple [1, 0, 2, 3]
RRF [0, 1, 2, 3]
A75 [1, 0, 2, 3]
GraphCouple mAP@R: 1.0
```

方括号里是从 0 开始的图片编号。GraphCouple 把第 2 张图片排在首位。RRF 按名次融合，A75 表示给编码器 A 分配 75% 的分数权重。这里的 1.0 仅代表示例成绩。

**下一步** · [复用已有索引](#gc-index) · [从图片和文本重建](#gc-raw) · [接入自己的图库](#gc-core)

### 可选 · 交给 Agent 运行

把[复现操作指南](docs/AGENT.md)的地址交给有仓库和终端访问权限的 Agent，或直接复制下面这段话。已有缓存或数据集的话，可以附上本地路径。

> 请阅读 https://github.com/WejeanLin/GraphCouple/blob/main/docs/AGENT.md 并按照指南在仓库中操作。检查我的 Python 环境、硬件和已有数据，选择当前能完成的最完整复现方式和合适的编码器配对。运行实验，将新结果与参考值逐项对照，报告实际覆盖范围、差异和缺少的输入。

如果目标明确，可以补一句**「用 P03 核对图 1 中 PhotoBench 英文查询的精度」**或**「在 Ext-COCO 上核对 P08」**。索引复算需要单独提供缓存。只有仓库代码时，Agent 可以运行核心示例、测试和归档核对。

<a name="gc-reproduction"></a>

## 🔬 实验复现

实验结果可与[表 1 配对成绩](data/results/table1_pairs.csv)、[表 1 单模型成绩](data/results/table1_singles.csv)和[表 2](data/results/table2.csv)逐项核对。

<a name="gc-index"></a>

### 1. 在 CPU 上复用已有索引

```sh
python -m reproduce.replay --cache /path/to/cache --check-only
python -m reproduce.replay --cache /path/to/cache
```

这条路线复用已有图库索引，重新生成排序和指标，无需重新编码图片或下载模型。默认使用已存分数，以尽可能贴近归档结果。如需用图库向量和查询向量重新计算分数，在两条命令中都加上 `--scores-from-index`。每次复算都会在 `runs/` 下新建目录，生成结果与对账报告。详见[缓存结构和对账说明](docs/REPRODUCE.md#clean-replay-with-existing-indexes)。

> **全量复算说明**　缓存需另行获取。此前用完整缓存复算时，主表 185 项均吻合。P11 有两项未列入主表的指标与归档相差约 0.000108 个百分点，超出严格校验容差。遇到这一情况，命令会返回退出码 1。请查看输出目录中的 `verification.json`，分别核对表格差异和未舍入指标的差异。

如果你有获准使用的 P08 缓存包，解压后可在 CPU 上复算 Ext-COCO 的 6 个表格单元格。缓存包包含两路分数和向量。解压方法、校验命令和预期结果见[可移植 P08 缓存说明](docs/REPRODUCE.md#portable-p08-cache)。

<a name="gc-raw"></a>

### 2. 从图片和文本重建索引

完整重建 29 个编码器的索引，需要按[完整环境配置指南](docs/REPRODUCE.md#rebuild-the-complete-paper-cache-from-images-and-text)另行准备原始数据集、评测清单、模型权重和兼容的编码器加载器。使用已获授权的历史加载器时，请设置 `GRAPHCOUPLE_OFFICIAL_REPO`。使用自己的加载器时，请在下方命令末尾加上 `--adapter my_encoders:load`，将示例替换为实际模块和函数名。在仓库根目录运行以下命令。

```sh
python -m reproduce.rebuild --full /path/to/raw-inputs
```

这条路线会编码图片和查询，建立新缓存，再执行检索与评测。新缓存和结果写入 `runs/`。不同环境下重新编码可能改变分数和排序。完整运行前，可以先用 [Ext-COCO 小规模示例](docs/REPRODUCE.md#start-from-original-images-and-text)跑通各个步骤。

<a name="gc-core"></a>

### 3. 直接使用核心算法

要重排自己的图库，请按相同的图片顺序传入两个编码器各自的余弦分数和单位化图像向量。

```python
from graphcouple import rank

order = rank(scores_a, scores_b, images_a, images_b, weight=0.5, image_ids=image_ids)
```

返回值是从 0 开始的图库下标排列。详见[算法说明](docs/ALGORITHM.md)。

<a name="gc-benchmark"></a>

## 📊 性能测量

**论文测量方法。** 在 RTX 4090 D（24 GB）上先预热 8 次，再逐条查询并同步 GPU，每批 1 条。计时从文本预处理开始，到生成最终排序结束，不包含模型加载和建索引。Ext-COCO 计时覆盖 1,332 条查询，PhotoBench 每种语言计时覆盖全部 1,187 条查询，包含未参与检索质量评分的查询。PhotoBench 的显存峰值取三个相册中的最大值。

**在本地测量。** 以下命令可测量单模型或双模型的资源消耗，无需实验室的模型加载器。本地示例和图 1 使用的编码器不同。硬件、模型选择和同时运行的其他任务都会影响实测结果。

```sh
python -m reproduce.benchmark
python -m pip install -e ".[smoke]"
python -m reproduce.benchmark --local /path/to/inputs --device cuda --weight 0.75
```

第一条命令使用合成数据在 CPU 上检查计时流程，显存字段为 `null`。实测时请安装支持 CUDA 的 PyTorch，将 [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) 的本地模型文件放入 `inputs/clip/`，将 JPEG 或 PNG 图片放入 `inputs/images/`，在 `inputs/queries.txt` 中按 UTF-8 编码每行写一条查询。再把 [MobileCLIP2-S2](https://huggingface.co/timm/MobileCLIP2-S2-OpenCLIP) 放入 `inputs/mobileclip/`，即可对比直接融合与 GraphCouple。去掉 `--device cuda` 可在 CPU 上计时。

脚本建立临时图库索引，再由独立进程复用。预热 8 次后，逐条统计从文本编码、打分到排序的耗时。显存按 PyTorch 分配峰值统计，单位为 GiB，分别测量包含建索引的全流程和模型已驻留时的查询阶段。双模型默认各占 50% 权重。

接入其他编码器时，将 `--local /path/to/inputs` 换成 `--factory my_module:build --full`。自行提供的 `build(device, build_index)` 返回查询文本列表和一组或两组 `(gallery, encode_text)`。建索引时保存图库，查询时重新加载。图库为逐行对齐的单位化 NumPy 矩阵，每条文本返回一个向量。

**如何读结果。** 双模型对照中的 `extra_ms` 是 GraphCouple 相比同权重直接融合每条查询多用的毫秒数，`extra_peak_bytes` 是两者查询阶段的峰值显存之差。可用 `--gc-first` 交换执行顺序，检查测量结果是否受顺序影响。

<a name="gc-layout"></a>

## 📁 仓库结构

```text
.
├── assets/                         # 中英文 README 共用的论文图片
│   └── images/                     # 两张英文原图
│       ├── architecture.png        # GraphCouple 的建索引、检索与重排流程图
│       └── figure-1-en.png         # 图 1，PhotoBench 英文查询的精度、参数量、显存和耗时对比
├── data/                           # 实验配置与参考结果
│   ├── metadata/                   # 定义评测口径的实验清单
│   │   ├── encoders.json           # 29 个编码器的权重版本与运行配置
│   │   └── pairs.csv               # 15 对编码器组合与固定 A/B 顺序
│   └── results/                    # 归档指标与论文表格参考值
│       ├── gt_cells.csv            # 按配对、权重及语境记录直接融合与 GraphCouple 的成绩
│       ├── rrf_reference.csv       # 各配对在不同评测范围内的 RRF 归档指标
│       ├── singles.csv             # 29 个单编码器的归档检索指标
│       ├── table1_pairs.csv        # 主文表 1 的配对方法与指标
│       ├── table1_singles.csv      # 主文表 1 的单编码器成绩
│       ├── table2.csv              # 主文表 2 的均值、增益与受益对数
│       └── table_s4_intervals.csv  # 归档的查询级配对置信区间
├── docs/                           # 算法、复现与核验文档
│   ├── AGENT.md                    # Agent 的环境选择、模型配对、运行和核验指南
│   ├── ALGORITHM.md                # GraphCouple 接口、公式、默认参数和边界行为
│   └── REPRODUCE.md                # 复现所需环境、命令与预期输出
├── graphcouple/                    # 可单独使用的 NumPy 算法与指标
│   ├── __init__.py                 # 导出 graphcouple 的公开 Python 接口
│   ├── core.py                     # GraphCouple、RRF、等权与加权分数融合
│   ├── metrics.py                  # 计算 mAP@R、R-precision、Recall、Hit 和 nDCG
│   └── quickstart.py               # 使用合成小图库的可运行示例
├── reproduce/                      # 论文复现实验的命令入口与工具
│   ├── __init__.py                 # 将 reproduce 声明为 Python 包
│   ├── adapters.py                 # 完整重建时接入历史编码器加载器
│   ├── audit.py                    # 用归档 CSV 核对论文表格
│   ├── benchmark.py                # 测量全流程与查询显存峰值、平均查询耗时和额外开销
│   ├── cache.py                    # 读取缓存与标注，对齐两路编码器的输出
│   ├── cache_builder.py            # 编码准备好的输入，写入向量、分数和索引
│   ├── intervals.py                # 计算查询级配对置信区间
│   ├── preflight.py                # 复算前检查缓存文件、标注和两路对齐情况
│   ├── raw_smoke.py                # 用原始图片与描述跑通小规模 Ext-COCO 示例
│   ├── rebuild.py                  # 原始数据示例与全量重建的命令入口
│   ├── replay.py                   # 使用已有分数或索引在 CPU 上复算的命令入口
│   └── reproduction.py             # 运行检索与评测，生成表格并对账
├── tests/                          # 算法与复现工具的自动化检查
│   └── test_release.py             # 测试排序、指标、缓存读写与复算核验
├── .gitattributes                  # 固定参考 CSV 换行格式，保持跨平台校验值一致
├── .gitignore                      # 忽略本地输入、运行产物和论文文件的规则
├── CITATION.cff                    # 供 GitHub 使用的软件引用信息
├── LICENSE                         # 源代码的 Apache 2.0 许可证
├── README.md                       # 英文项目首页
├── README-CN.md                    # 简体中文项目首页
├── pyproject.toml                  # Python 包信息、可选依赖及命令入口
└── requirements.txt                # 归档核对使用的固定 NumPy 版本
```

`private-inputs/` 存放本地实验输入，`runs/` 存放运行产物，`paper/` 存放本地论文文件。这三个目录均由 Git 忽略。

## 📖 引用

如果 GraphCouple 对你的研究有所帮助，欢迎[引用我们的工作](CITATION.cff)。

## 📄 许可证

本项目采用 [Apache 2.0 许可证](LICENSE)。
