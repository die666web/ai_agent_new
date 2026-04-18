from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class HypothesisItem:
    hypothesis: str
    rationale: str
    suggested_math_logic: str = ""
    math_skeleton: str = ""  # Abstract structural blueprint, e.g. 'ts_corr(momentum, volume, n)'
    primary_function: str = ""  # Key differentiating operator, e.g. 'ts_corr'
    theme_mode: str = ""
    themes: list[str] = field(default_factory=list)
    source_features: list[str] = field(default_factory=list)


@dataclass
class FormulaCandidate:
    formula: str
    hypothesis: str
    rationale: str


@dataclass
class CodeArtifact:
    formula: str
    function_name: str
    code: str


@dataclass
class MetricResult:
    formula: str
    ic: float
    rankic: float
    icir: float
    cv_folds: list[dict[str, float]] = field(default_factory=list)


@dataclass
class DecisionResult:
    keep: bool
    reason: str


@dataclass
class IterationRecord:
    iteration: int
    candidate: FormulaCandidate
    metric: MetricResult
    decision: DecisionResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "candidate": asdict(self.candidate),
            "metric": asdict(self.metric),
            "decision": asdict(self.decision),
        }


@dataclass
class TraceMemory:
    success_examples: list[dict[str, Any]] = field(default_factory=list)
    failure_examples: list[dict[str, Any]] = field(default_factory=list)
