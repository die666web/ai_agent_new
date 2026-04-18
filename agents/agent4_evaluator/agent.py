from __future__ import annotations

from config.settings import FrameworkSettings
from core.types import DecisionResult, FormulaCandidate, MetricResult


class Agent4Evaluator:
    def __init__(self, settings: FrameworkSettings) -> None:
        self.settings = settings

    def run(self, candidate: FormulaCandidate, metric: MetricResult) -> DecisionResult:
        # Long-Only strategy requires STRICTLY POSITIVE IC/RankIC
        base_metric_ok = (
            metric.ic > 0
            and metric.rankic > 0
            and metric.icir >= self.settings.min_icir
        )

        cv_folds = metric.cv_folds or []
        if cv_folds:
            cv_pass_count = 0
            for fold in cv_folds:
                if (
                    float(fold.get("ic", 0.0)) > 0
                    and float(fold.get("rankic", 0.0)) > 0
                ):
                    cv_pass_count += 1
            cv_pass_ratio = cv_pass_count / max(len(cv_folds), 1)
            cv_ok = cv_pass_ratio >= self.settings.min_cv_pass_ratio
        else:
            cv_pass_ratio = 0.0
            cv_ok = False

        rationale_ok = len(candidate.rationale) >= 20
        keep = bool(base_metric_ok and rationale_ok and (cv_ok or not cv_folds))

        if keep:
            reason = (
                f"Accepted: base metrics pass with CV ratio={cv_pass_ratio:.2f}."
                if cv_folds
                else "Accepted: base metrics and rationale are consistent."
            )
        else:
            reason = (
                f"Rejected: ic={metric.ic:.4f}, rankic={metric.rankic:.4f}, icir={metric.icir:.4f}, "
                f"cv_ratio={cv_pass_ratio:.2f}, or rationale is too weak."
            )
        return DecisionResult(keep=keep, reason=reason)
