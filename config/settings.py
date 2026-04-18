from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv


@dataclass
class FrameworkSettings:

    # Runtime
    iterations: int = 5
    formulas_per_iteration: int = 5

    # Input paths
    # wq101_pdf_path: str = "data/101_formulaic_alphas.pdf"
    # wq101_jsonl_fallback_path: str = "data/101_formulaic_alphas.jsonl"
    alpha158_jsonl_path: str = "data/alpha158_knowledge.jsonl"

    # Output paths
    successful_dataset_path: str = "data/outputs/successful_dataset.jsonl"
    failed_dataset_path: str = "data/outputs/failed_dataset.jsonl"
    trace_memory_path: str = "data/outputs/trace_memory.json"
    ast_fingerprints_path: str = "data/ast_fingerprints.json"  # skeleton + formula dedup store

    # OpenRouter
    openrouter_api_key: str | None = None
    openrouter_model: str = "openai/gpt-4.1"
    openrouter_max_tokens: int = 1024

    llm_temperature_agent1: float = 0.85
    llm_temperature_agent2: float = 0.7
    llm_temperature_agent3: float = 0.2
    llm_temperature_agent4: float = 0.2

    # AST filter thresholds
    ast_max_depth: int = 12
    ast_max_nodes: int = 120
    ast_similarity_threshold: float = 0.75

    # Metric thresholds
    min_ic_abs: float = 0.003
    min_rankic_abs: float = 0.003
    min_icir: float = 0.02
    cv_splits: int = 4
    min_cv_pass_ratio: float = 0.5

    # Factor generation types for Agent 1 prompt
    factor_generation_types: list[str] = field(default_factory=lambda: [
        "Trend & Momentum",
        "Mean Reversion & Overreaction",
        "Liquidity & Volume Profile",
        "Volatility Dynamics",
        "Market Microstructure",
    ])

    @classmethod
    def from_env(cls) -> "FrameworkSettings":
        load_dotenv()  # Load environment variables from .env file
        obj = cls()
        obj.openrouter_api_key = os.getenv("OPENROUTER_API_KEY", obj.openrouter_api_key)
        obj.openrouter_model = os.getenv("OPENROUTER_MODEL", obj.openrouter_model)
        raw_max_tokens = os.getenv("OPENROUTER_MAX_TOKENS")
        if raw_max_tokens:
            try:
                obj.openrouter_max_tokens = int(raw_max_tokens)
            except ValueError:
                pass
        obj.alpha158_jsonl_path = os.getenv("ALPHA158_JSONL_PATH", obj.alpha158_jsonl_path)
        obj.ast_fingerprints_path = os.getenv("AST_FINGERPRINTS_PATH", obj.ast_fingerprints_path)
        return obj
