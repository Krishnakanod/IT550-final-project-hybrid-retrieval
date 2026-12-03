# Hybrid Information Retrieval

A comparative study of lexical, dense and hybrid information retrieval systems on SciFact and NFCorpus using BM25, MiniLM, cross-encoder re-ranking and FAISS.

## Overview

The objective of this project is to investigate the effectiveness of traditional lexical retrieval and neural retrieval methods, both independently and when combined into a hybrid retrieval system.

The project also investigates the effect of domain-specific fine-tuning, training-data coverage, training epochs, fusion parameters and cross-encoder re-ranking on retrieval effectiveness.

The final retrieval pipeline is selected using validation performance and implemented using FAISS HNSW for approximate nearest-neighbour search.

## Implemented Methods

- BM25 lexical retrieval
- Pretrained MiniLM dense retrieval
- Fine-tuned bi-encoder with masked Multiple Negatives Ranking Loss
- Reciprocal Rank Fusion (RRF)
- Weighted score fusion
- Pretrained cross-encoder re-ranking
- Fine-tuned cross-encoder re-ranking
- Validation-based model and parameter selection
- FAISS HNSW approximate vector retrieval
- Live retrieval and query-level error analysis

## Datasets

The experiments use two datasets from the BEIR benchmark.

| Characteristic | SciFact | NFCorpus |
|---|---:|---:|
| Documents | 5,183 | 3,633 |
| Training queries | 647 | 2,590 |
| Validation queries | 162 | 324 |
| Test queries | 300 | 323 |
| Mean relevant documents per test query | 1.13 | 38.19 |
| Positive relevance grades | 1 | 1, 2 |

SciFact focuses on scientific evidence retrieval, while NFCorpus focuses on biomedical information retrieval.

## Experimental Design

Seven first-stage retrieval systems are evaluated:

| ID | Retrieval method |
|---|---|
| S01 | BM25 |
| S02 | Pretrained dense |
| S03 | Fine-tuned dense |
| S04 | BM25 + pretrained dense (RRF) |
| S05 | BM25 + fine-tuned dense (RRF) |
| S06 | BM25 + pretrained dense (weighted fusion) |
| S07 | BM25 + fine-tuned dense (weighted fusion) |

Each first-stage system is evaluated without re-ranking, with a pretrained cross-encoder and with a fine-tuned cross-encoder.

This results in 21 retrieval configurations per dataset and 42 dataset-system combinations for each complete comparison.

Different training-data and epoch budgets are investigated while retaining the same dataset partitions.

## Models

| Component | Model |
|---|---|
| Bi-encoder | sentence-transformers/all-MiniLM-L6-v2 |
| Cross-encoder | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| Embedding dimension | 384 |
| Maximum sequence length | 256 |
| Dense similarity | Cosine similarity |
| Vector index | FAISS HNSW |

## Bi-Encoder Training

The effect of increasing training-data coverage and training epochs is investigated using dataset-specific relevance judgments.

### Full-data training results

| Dataset | Positive pairs | Epochs | Validation nDCG@10 | Test nDCG@10 |
|---|---:|---:|---:|---:|
| SciFact | 746 | 2 | 0.7297 | 0.6765 |
| SciFact | 746 | 5 | **0.7561** | **0.7055** |
| NFCorpus | 110,575 | 2 | 0.3574 | 0.3479 |
| NFCorpus | 110,575 | 5 | **0.3814** | **0.3582** |

The five-epoch bi-encoder was selected for both datasets based on validation performance.

## Cross-Encoder Training

| Dataset | Epochs | Training examples per epoch | Best hybrid CE system | Validation nDCG@10 |
|---|---:|---:|---|---:|
| SciFact | 1 | 2,984 | S21 | 0.7243 |
| SciFact | 3 | 2,984 | S19 | 0.7406 |
| NFCorpus | 1 | 436,103 | S19 | 0.2317 |

Although cross-encoder re-ranking improved some retrieval configurations, it did not improve the validation-selected hybrid sufficiently to justify inclusion in the final pipeline.

## Final Retrieval Architecture

Both datasets selected S07: weighted fusion of BM25 and fine-tuned MiniLM without cross-encoder re-ranking.

```mermaid
flowchart TD
    Q[User Query] --> B[BM25 Retrieval]
    Q --> D[Fine-tuned MiniLM]
    D --> H[FAISS HNSW Search]
    B --> N[Min-Max Score Normalization]
    H --> N
    N --> F["Weighted Fusion: BM25 0.4, Dense 0.6"]
    F --> R[Final Ranked Documents]
```

### FAISS Configuration

| Parameter | Value |
|---|---|
| Index | HNSW |
| Vector dimension | 384 |
| Similarity | Inner product |
| M | 32 |
| efConstruction | 200 |
| efSearch | 256 |
| Retrieval depth | 100 |

## Final Experimental Results

The following results correspond to the selected FAISS HNSW hybrid pipeline on the complete test partitions.

| Dataset | nDCG@10 | Recall@100 | MRR@10 | MAP@100 |
|---|---:|---:|---:|---:|
| SciFact | **0.7548** | **0.9743** | **0.7225** | **0.7160** |
| NFCorpus | **0.3906** | **0.4377** | **0.5585** | **0.2190** |

### Effect of Increasing the Training Budget

| Dataset | Metric | Restricted training | Full-data training |
|---|---|---:|---:|
| SciFact | nDCG@10 | 0.7393 | 0.7548 |
| SciFact | Recall@100 | 0.9727 | 0.9743 |
| SciFact | MRR@10 | 0.7041 | 0.7225 |
| SciFact | MAP@100 | 0.7003 | 0.7160 |
| NFCorpus | nDCG@10 | 0.3589 | 0.3906 |
| NFCorpus | Recall@100 | 0.3271 | 0.4377 |
| NFCorpus | MRR@10 | 0.5658 | 0.5585 |
| NFCorpus | MAP@100 | 0.1721 | 0.2190 |

Increasing the training budget was particularly beneficial for NFCorpus, improving Recall@100 by approximately 33.8% and MAP@100 by approximately 27.2%.

## Final Pipeline Testing

The saved retrieval pipeline was tested independently without retraining the models.

| Testing category | Number of cases |
|---|---:|
| Random benchmark queries | 20 |
| Manually written queries | 10 |
| Edge-case inputs | 6 |
| Total | 36 |

For the twenty randomly selected benchmark queries:

- Saved and live top-100 document overlap: 100%.
- Saved and live top-10 document overlap: 100%.
- Identical top-ranked documents: 20/20.
- Identical nDCG@10 values: 20/20.

Empty and whitespace-only queries were correctly rejected. Unrecognizable non-empty inputs returned nearest-neighbour results, revealing a limitation of the retrieval system.

### Retrieval Efficiency

| Measurement | SciFact | NFCorpus |
|---|---:|---:|
| ANN overlap@100 | 99.943% | 99.932% |
| Index size | 9.37 MB | 6.57 MB |
| Mean live query latency | 17.84 ms | 12.66 ms |
| P95 live query latency | 22.10 ms | 14.01 ms |

Live latency was measured on ten benchmark queries per dataset after initialization and warm-up.

## Key Findings

- BM25 provides a strong baseline, particularly for queries containing specific scientific terminology.
- Dense retrieval improves relevant-document coverage, especially on NFCorpus.
- Hybrid retrieval combines complementary lexical and semantic information.
- Increasing training-data coverage improves dense and hybrid retrieval effectiveness.
- Cross-encoder re-ranking does not necessarily improve an already strong first-stage ranking.
- A high Recall@100 does not guarantee good top-ten ranking effectiveness.
- FAISS HNSW provides high agreement with exact dense retrieval for both datasets.
- The final saved retrieval pipeline can be used for live inference without retraining.

## Installation

Install the required Python packages using:

```bash
pip install -r requirements.txt
```

The main technologies used are Python, PyTorch, Sentence Transformers, Transformers, NumPy, Pandas, NLTK, Matplotlib and FAISS.

The larger neural model training experiments were performed using Kaggle GPU resources. The final pipeline also supports CPU inference.

## Running the Project

The project contains the retrieval and training scripts, experimental notebooks, saved results, evaluation figures and project report.

To use the final retrieval demonstration:

1. Install the required dependencies.
2. Restore the SciFact and NFCorpus datasets if they are not included.
3. Restore the selected model checkpoints, FAISS indexes and document identifier mappings from the same experimental snapshot.
4. Open `Final_Pipeline_Testing.ipynb`.
5. Execute the model initialization and live retrieval cells.
6. Enter a query and select the corresponding dataset.

Example queries:

- Scientific claim: Vitamin D deficiency increases the risk of osteoporosis.
- Biomedical query: Foods that help reduce cholesterol.

The system returns ranked documents with retrieval scores. It retrieves potentially relevant evidence and does not independently verify scientific or medical claims.

## References

- [BEIR Benchmark](https://github.com/beir-cellar/beir)
- [SciFact](https://github.com/allenai/scifact)
- [NFCorpus](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/)
- [Sentence Transformers](https://www.sbert.net/)
- [MiniLM Bi-Encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [MiniLM Cross-Encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)
- [FAISS](https://github.com/facebookresearch/faiss)

## Acknowledgements

This project was developed as part of the IT550 Information Retrieval course.

The datasets, pretrained models and supporting libraries are credited to their respective authors.
:::