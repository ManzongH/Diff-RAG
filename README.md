<div align="center">

<h1>Diff-RAG</h1>
<p><strong>Select-and-Diffuse Retrieval for Multi-Hop GraphRAG</strong></p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" /></a>
  <img src="https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white" alt="CUDA 12.8" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License" /></a>
</p>

<p>
  <a href="#overview">Overview</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#train-a-policy">Training</a> ·
  <a href="#license">License</a>
</p>

</div>

## Overview

Diff-RAG selects query-conditioned paths over entity relations and co-occurrence links, then diffuses the visited-entity weights through the entity–document graph to rank supporting documents.

<p align="center">
  <img src="assets/method.png" alt="Diff-RAG method overview from the paper" width="100%" />
  <br><sub>Query-conditioned path selection and global entity–document diffusion.</sub>
</p>

**Select paths** → **Weight visited entities** → **Diffuse and rank documents**

<details>
<summary>View the motivation figure from the paper</summary>

<p align="center">
  <img src="assets/motivation.png" alt="Diff-RAG motivation from the paper" width="85%" />
</p>

Paper illustration: path selection and diffusion address structural brittleness and semantic drift.

</details>

## Quick start

### 1. Install

Requires Python 3.11+, Linux, an NVIDIA GPU compatible with CUDA 12.8, and access to Hugging Face and OpenAI-compatible chat/embedding services. Run commands from the repository root.

```bash
git clone https://github.com/ManzongH/Diff-RAG.git
cd Diff-RAG
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt tensorboard \
  --extra-index-url https://download.pytorch.org/whl/cu128
```

### 2. Configure

1. Set the following environment variables for API access:

   ```bash
   export DIFFRAG_LLM_API_KEY="your-chat-api-key"
   export DIFFRAG_LLM_BASE_URL="https://api.openai.com/v1"
   export DIFFRAG_LLM_MODEL="gpt-4"
   export DIFFRAG_EMBEDDING_API_KEY="your-embedding-api-key"
   export DIFFRAG_EMBEDDING_BASE_URL="https://api.openai.com/v1"
   export DIFFRAG_EMBEDDING_MODEL="text-embedding-3-small"
   ```

2. Download the pre-trained policy checkpoint:

   **[Download model.pt from Google Drive](https://drive.google.com/file/d/1EvsBxLm7mH6e7-EoYd8Q_fkm0S_lXnsN/view?usp=drive_link)**

   Place it at `checkpoints/model.pt`. To train your own policy, see the training section below.

3. Start the Redis cache:

   ```bash
   docker run -d --name diffrag-redis -p 6379:6379 redis:7
   ```

### 3. Retrieve

Build the graph and embeddings for the bundled `wikiQA` subset, then run retrieval:

```bash
python - <<'PYCODE'
from config import RunningConfig
from preprocess_dataset import main as preprocess

preprocess(RunningConfig(dataset_name="wikiQA"))
PYCODE

python - <<'PYCODE'
from config import RunningConfig
from run import main

main(RunningConfig(
    dataset_name="wikiQA",
    checkpoint="checkpoints/model.pt",
    device="cuda",
    do_reasoning=False,
    ablation=False,
))
PYCODE
```

Indexing calls the configured APIs and caches outputs under `output/wikiQA/`. Retrieval prints metrics; set `do_reasoning=True` to also generate and evaluate answers. This implementation requires CUDA.

`dataset/wikiQA/` contains a 2WikiMultiHopQA subset (1,000 questions, 9,594 corpus records). HotpotQA and MuSiQue include conversion scripts only. Each prepared dataset needs `corpus.jsonl` and `questions.jsonl`; see the bundled records for the schema.

## Train a policy

```bash
python train_on_multi_dataset.py
```

Configure datasets and hyperparameters in [config.py](config.py). Trained weights are saved to `checkpoints/`.

## Implementation notes

This release corrects three implementation details to align with the paper: document context fusion in the path scorer, entity seed aggregation using mean of visit scores, and NDCG reward filtering. Checkpoints trained before these corrections may behave differently.

## License

[MIT](LICENSE). The bundled [2WikiMultiHopQA](https://github.com/Alab-NII/2wikimultihop) data retain their upstream terms. Figures are rendered from the paper's original method and motivation diagrams.

## About

This work is developed by the Data Mining and Computing Lab (DMiC Lab) at Hefei University of Technology. For more research on knowledge graphs, retrieval-augmented generation, and data mining, visit our [GitHub organization](https://github.com/DMiC-Lab-HFUT) or explore other projects at [lab.zhonghuapu.com](https://lab.zhonghuapu.com/).
