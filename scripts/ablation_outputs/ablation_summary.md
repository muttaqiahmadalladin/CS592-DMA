# Chunking Ablation Summary

| Experiment | Chunking | Embeddings | Agentic dynamic-k | Papers | Pooled Precision | Pooled Recall | Macro Precision | Macro Recall |
|---|---|---|---:|---:|---:|---:|---:|---:|
| naive_openai | naive | openai | False | 10 | 0.3248 | 0.1776 | 0.1275 | 0.1021 |
| naive_chroma_default | naive | chroma_default | False | 10 | 0.4467 | 0.3131 | 0.3344 | 0.2422 |
| section_openai | section | openai | False | 10 | 0.2932 | 0.3411 | 0.2546 | 0.4010 |
| section_chroma_default | section | chroma_default | False | 10 | 0.3649 | 0.4860 | 0.3477 | 0.5570 |
| section_agentic_openai | section | openai | True | 10 | 0.3662 | 0.3645 | 0.3386 | 0.3854 |
| section_agentic_chroma_default | section | chroma_default | True | 10 | 0.3931 | 0.4813 | 0.3496 | 0.4841 |
