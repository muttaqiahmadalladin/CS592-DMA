"""
Named experiment configurations for the chunking ablation study.

These are intentionally small wrappers around the shared dataclass so the top-level
experiment scripts stay easy to read and easy to own.
"""

from utils.ablation_core import ExperimentConfig


NAIVE_OPENAI = ExperimentConfig(
    name="naive_openai",
    description="Naive token chunking with OpenAI text-embedding-3-small retrieval.",
    chunking_mode="naive",
    embedding_backend="openai",
    agentic_dynamic_k=False,
)

NAIVE_CHROMA_DEFAULT = ExperimentConfig(
    name="naive_chroma_default",
    description="Naive token chunking with Chroma's DefaultEmbeddingFunction retrieval.",
    chunking_mode="naive",
    embedding_backend="chroma_default",
    agentic_dynamic_k=False,
)

SECTION_OPENAI = ExperimentConfig(
    name="section_openai",
    description="Section-aware chunking with OpenAI text-embedding-3-small retrieval.",
    chunking_mode="section",
    embedding_backend="openai",
    agentic_dynamic_k=False,
)

SECTION_CHROMA_DEFAULT = ExperimentConfig(
    name="section_chroma_default",
    description="Section-aware chunking with Chroma's DefaultEmbeddingFunction retrieval.",
    chunking_mode="section",
    embedding_backend="chroma_default",
    agentic_dynamic_k=False,
)

SECTION_AGENTIC_OPENAI = ExperimentConfig(
    name="section_agentic_openai",
    description=(
        "Section-aware chunking with OpenAI text-embedding-3-small retrieval and "
        "agentic dynamic-k retries."
    ),
    chunking_mode="section",
    embedding_backend="openai",
    agentic_dynamic_k=True,
)

SECTION_AGENTIC_CHROMA_DEFAULT = ExperimentConfig(
    name="section_agentic_chroma_default",
    description=(
        "Section-aware chunking with Chroma's DefaultEmbeddingFunction retrieval and "
        "agentic dynamic-k retries."
    ),
    chunking_mode="section",
    embedding_backend="chroma_default",
    agentic_dynamic_k=True,
)


ALL_EXPERIMENTS = [
    NAIVE_OPENAI,
    NAIVE_CHROMA_DEFAULT,
    SECTION_OPENAI,
    SECTION_CHROMA_DEFAULT,
    SECTION_AGENTIC_OPENAI,
    SECTION_AGENTIC_CHROMA_DEFAULT,
]
