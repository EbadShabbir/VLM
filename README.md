# Argus: Can Argus Judge Them All? Comparing VLMs Across Domains

[![arXiv](https://img.shields.io/badge/arXiv-2507.01042-b31b1b.svg)](https://arxiv.org/abs/2507.01042)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#-license)

Official code for the paper **"Can Argus Judge Them All? Comparing VLMs Across Domains"**.

**Harsh Joshi**, Gautam Siddharth Kashyap, Rafiq Ali, Ebad Shabbir, Niharika Jain, Sarthak Jain, Jiechao Gao, Usman Naseem

📄 **Paper:** [arXiv:2507.01042](https://arxiv.org/abs/2507.01042)

---

Argus is a benchmarking framework for evaluating **Vision-Language Models (VLMs)**, notably **CLIP**, **BLIP** and **LXMERT**, across a diverse set of multimodal tasks and datasets. Named after the all-seeing giant of Greek mythology, Argus systematically examines the strengths, weaknesses and generalization of leading VLMs, with a focus on **cross-domain consistency, efficiency and real-world deployment** in resource-constrained environments.

> **Note:** The results in this README come from the experiments in this repository. See the paper for the latest results and the full set of models evaluated.

---

## 📚 Supported Datasets

Argus benchmarks VLMs on five representative datasets, each targeting a different aspect of multimodal understanding:

- **COCO**: large-scale dataset for object detection, segmentation and captioning.
- **Flickr30k**: image captioning dataset with diverse, real-world scenes.
- **CLEVR**: synthetic dataset for compositional language and visual reasoning.
- **VCR**: Visual Commonsense Reasoning dataset for image-based question answering and rationale selection.
- **Visual Genome**: dataset with dense object, attribute and relationship annotations for fine-grained scene understanding.

Prepare each dataset in the `data/` directory as described in the corresponding experiment scripts.

---

## 🧠 Vision-Language Models Benchmarked

| Model      | Core strengths                                          | Key weaknesses                                 |
|------------|---------------------------------------------------------|------------------------------------------------|
| **CLIP**   | Strong generalization, robust cross-domain consistency  | Weaker in generation and structured reasoning  |
| **BLIP**   | Excels on curated data; strong captioning and retrieval | Variable on less curated domains               |
| **LXMERT** | Superior in structured visual reasoning tasks           | Less adaptable, higher resource use            |

- **CLIP** (Contrastive Language–Image Pretraining): strong zero-shot generalization through contrastive learning on web-scale image–text pairs.
- **BLIP** (Bootstrapping Language-Image Pre-training): uses a multimodal mixture of encoder-decoder (MED) architecture for unified understanding and generation, with caption bootstrapping and multi-task objectives.
- **LXMERT**: transformer with cross-modal attention, optimized for structured reasoning and VQA.

---

## 🛠️ Usage

### 1. Installation

```bash
git clone https://github.com/EbadShabbir/Argus_Resource.git
cd Argus_Resource
pip install -r requirements.txt
```

**Core dependencies:**
- Python 3.8+
- PyTorch
- Transformers
- OpenAI CLIP
- Additional packages listed in `requirements.txt`

### 2. Embedding Extraction

Extract image–text embeddings for a dataset (COCO shown as an example):

```bash
python blip_embedding_extractor.py --input data/coco/ --output embeddings/blip_coco.pkl
python clip_embedding_extractor.py --input data/coco/ --output embeddings/clip_coco.pkl
```

### 3. Training and Evaluation

Run the experiment scripts for each model:

- `blip-model.py`: BLIP experiments
- `clip-model.py`: CLIP experiments
- `vcr-blip-model.py`: BLIP on the VCR dataset
- `Clever_blip_model.py`: BLIP on CLEVR
- `Clever_clip_model.py`: CLIP on CLEVR

---

## 🧩 File Structure

| File/Folder              | Description                                  |
|--------------------------|----------------------------------------------|
| `Clever_clip&blip/`      | CLEVR experiments with CLIP and BLIP         |
| `Coco_vlip&clip/`        | COCO experiments with CLIP and BLIP          |
| `Flickr30k_clip&blip/`   | Flickr30k experiments with CLIP and BLIP     |
| `VCR_clip&blip/`         | VCR experiments with CLIP and BLIP           |
| `vgenome_blip&clip/`     | Visual Genome experiments with BLIP and CLIP |
| `README.md`              | Project documentation                        |

---

## ⚡ Experiments and Results

### Evaluation Dimensions

- **Prediction accuracy** (retrieval, captioning, reasoning)
- **Generation quality** (BLEU, METEOR, CIDEr, SPICE)
- **Computational efficiency** (latency, memory, FLOPs, throughput)
- **Generalization**, measured with the **Cross-Dataset Consistency (CDC)** metric

### Main Findings

| Task / Metric                  | BLIP                        | CLIP                  | LXMERT                          |
|--------------------------------|-----------------------------|-----------------------|---------------------------------|
| **Image–text retrieval**       | Best on COCO, Flickr30k     | Strong generalization | Best on Visual Genome           |
| **Caption generation**         | Highest BLEU, METEOR, CIDEr | Weakest               | Competitive BLEU, lower diversity |
| **Visual reasoning (CLEVR)**   | 89.7%                       | 84.5%                 | **96.3%**                       |
| **Commonsense QA (VCR)**       | 74.8% (Q→A)                 | 62.3% (Q→A)           | 70.2% (Q→A), **71.5% (QA→R)**   |
| **Efficiency (COCO latency)**  | 120 ms                      | **30 ms**             | 150 ms                          |
| **CDC (generalization)**       | 0.76                        | **0.92**              | 0.64                            |

- **BLIP** performs best in captioning and retrieval, especially on curated datasets.
- **CLIP** is the most robust across domains, with the top CDC score (0.92), which suits general-purpose, real-world deployment.
- **LXMERT** excels at structured reasoning and VQA but is less efficient and generalizes less well.

---

## 🧮 Cross-Dataset Consistency (CDC) Metric

**Cross-Dataset Consistency (CDC)** measures how reliably a model maintains its performance across multiple datasets:

$$
\mathrm{CDC}(M_j) = 1 - \frac{1}{|D|} \sum_{i=1}^{|D|} \left| \frac{a_{i,j} - \bar{a}_j}{\bar{a}_j} \right|
$$

where:
- $M_j$ is the model being evaluated,
- $D$ is the set of datasets,
- $a_{i,j}$ is the accuracy (or other relevant metric) of model $M_j$ on dataset $i$,
- $\bar{a}_j$ is the mean performance of $M_j$ across all datasets.

**Interpretation:**
- **CDC = 1**: performance is perfectly consistent across all datasets.
- **Lower CDC**: performance fluctuates more between datasets.

**Industrial relevance:** CDC rewards models that deliver *balanced* performance, which matters for robust, fair and reproducible AI systems.

---

## 🏁 Benchmarking Protocol

- Unified preprocessing (image resizing, text tokenization, normalization)
- Batch inference on consistent hardware (NVIDIA A100 GPU, batch size 32)
- Multiple random splits for statistical rigor
- No test-time augmentation or ensembling

---

## 🏆 Summary: VLMs Across Domains

| Model  | Retrieval | Captioning | Reasoning | Efficiency | Generalization (CDC) |
|--------|-----------|------------|-----------|------------|----------------------|
| BLIP   | ★★★★☆     | ★★★★★      | ★★★☆☆     | ★★☆☆☆      | ★★★☆☆                |
| CLIP   | ★★★★☆     | ★★☆☆☆      | ★★☆☆☆     | ★★★★★      | ★★★★★                |
| LXMERT | ★★★☆☆     | ★★★☆☆      | ★★★★★     | ★☆☆☆☆      | ★★☆☆☆                |

---

## ⚠️ Limitations

- Benchmarks may not capture real-world diversity, noise or domain-specific constraints.
- No task-specific fine-tuning; results reflect fixed pretrained checkpoints.
- Evaluation on edge devices in this repository is limited to theoretical analysis because of hardware constraints.

---

## 📖 Citation

If you use this code or the CDC metric, please cite:

```bibtex
@article{joshi2025argus,
  title   = {Can Argus Judge Them All? Comparing VLMs Across Domains},
  author  = {Joshi, Harsh and Kashyap, Gautam Siddharth and Ali, Rafiq and Shabbir, Ebad and Jain, Niharika and Jain, Sarthak and Gao, Jiechao and Naseem, Usman},
  journal = {arXiv preprint arXiv:2507.01042},
  year    = {2025}
}
```

---

## 🤝 Contributing

Contributions are welcome. Open an issue or submit a pull request for improvements, bug fixes or new features.

---

## 📄 License

This project is released under the MIT License.

---

## 📬 Contact

For questions or collaboration, please open an issue or contact the maintainer.

---


