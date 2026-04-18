from __future__ import annotations

import pandas as pd

from agents.agent1_hypothesis.agent import Agent1Hypothesis
from agents.agent2_formula.agent import Agent2Formula
from agents.agent3_codegen.agent import Agent3Codegen
from agents.agent4_evaluator.agent import Agent4Evaluator
from config.settings import FrameworkSettings
from core.trace_memory import load_trace_memory, save_trace_memory
from core.types import FormulaCandidate, HypothesisItem, IterationRecord, MetricResult
from datasets.io_jsonl import append_jsonl
from filters.formula_dedup import (
    is_formula_duplicate,
    load_fingerprint_store,
    register_formula,
    save_fingerprint_store,
)
from filters.formula_prefilter import FormulaPreFilter
from filters.orthogonality import check_orthogonality
from llm.openrouter_client import OpenRouterLLM
from quant.data_utils import load_ohlcv_csv
from quant.formula_runtime import eval_formula
from quant.ic_metrics import compute_time_split_cv_metrics, summarize_ic_metrics


class AlphaMiningLoop:
    def __init__(self, settings: FrameworkSettings) -> None:
        self.settings = settings
        self.llm = OpenRouterLLM(
            model=settings.openrouter_model,
            api_key=settings.openrouter_api_key,
            temperature=settings.llm_temperature_agent1,
            max_tokens=settings.openrouter_max_tokens,
        )
        self.agent1 = Agent1Hypothesis(self.llm)
        self.agent2 = Agent2Formula(self.llm)
        self.agent3 = Agent3Codegen()
        self.agent4 = Agent4Evaluator(settings)
        self.prefilter = FormulaPreFilter(
            max_depth=settings.ast_max_depth,
            max_nodes=settings.ast_max_nodes,
            similarity_threshold=settings.ast_similarity_threshold,
        )

    def run(self, ohlcv_path: str, iterations: int | None = None) -> None:
        panel = load_ohlcv_csv(ohlcv_path)
        trace = load_trace_memory(self.settings.trace_memory_path)
        total_iter = iterations or self.settings.iterations

        fp_store = load_fingerprint_store(self.settings.ast_fingerprints_path)

        memory_bank_signals: list[pd.DataFrame] = []

        for it in range(1, total_iter + 1):
            hypotheses = self.agent1.run(
                trace,
                self.settings.formulas_per_iteration,
                temperature=self.settings.llm_temperature_agent1,
                used_primary_functions=fp_store.get("used_primary_functions", {}),
            )
            if not hypotheses:
                save_fingerprint_store(self.settings.ast_fingerprints_path, fp_store)
                continue

            formulas = self.agent2.run(
                hypotheses,
                len(hypotheses),
                temperature=self.settings.llm_temperature_agent2,
            )
            if not formulas:
                save_fingerprint_store(self.settings.ast_fingerprints_path, fp_store)
                continue

            candidates: list[FormulaCandidate] = []
            for candidate in formulas:
                if is_formula_duplicate(candidate.formula, fp_store):
                    continue
                register_formula(candidate.formula, fp_store)

                # Extract primary function from hypothesis if available
                fn = candidate.hypothesis
                for hyp in hypotheses:
                    if hyp.hypothesis == candidate.hypothesis:
                        fn = hyp.primary_function
                        break
                
                if fn:
                    usage = fp_store.setdefault("used_primary_functions", {})
                    usage[fn] = usage.get(fn, 0) + 1

                candidates.append(candidate)

            if not candidates:
                save_fingerprint_store(self.settings.ast_fingerprints_path, fp_store)
                continue

            filtered = self.prefilter.filter_batch(candidates)
            if not filtered:
                save_fingerprint_store(self.settings.ast_fingerprints_path, fp_store)
                continue

            artifacts = self.agent3.run(filtered)
            valid_artifact_formulas = {artifact.formula for artifact in artifacts}

            evaluatable = [c for c in filtered if c.formula in valid_artifact_formulas]
            if not evaluatable:
                save_fingerprint_store(self.settings.ast_fingerprints_path, fp_store)
                continue
            for idx, candidate in enumerate(evaluatable[: self.settings.formulas_per_iteration], 1):
                try:
                    factor_df = eval_formula(candidate.formula, panel)

                    max_corr = check_orthogonality(factor_df, memory_bank_signals)
                    if max_corr >= 0.7:
                        continue

                    ic, rankic, icir = summarize_ic_metrics(factor_df, panel)
                    cv_folds = compute_time_split_cv_metrics(
                        factor_df,
                        panel,
                        splits=self.settings.cv_splits,
                    )

                except Exception as exc:
                    ic, rankic, icir = 0.0, 0.0, 0.0
                    fail_metric = MetricResult(
                        formula=candidate.formula,
                        ic=ic, rankic=rankic, icir=icir, cv_folds=[],
                    )
                    record = IterationRecord(
                        iteration=it,
                        candidate=candidate,
                        metric=fail_metric,
                        decision=self.agent4.run(candidate, fail_metric),
                    )
                    record.decision.keep = False
                    record.decision.reason = f"Execution error: {exc}"
                    append_jsonl(self.settings.failed_dataset_path, record.to_dict())
                    trace.failure_examples.append(record.to_dict())
                    continue

                metric = MetricResult(
                    formula=candidate.formula,
                    ic=ic, rankic=rankic, icir=icir, cv_folds=cv_folds,
                )
                decision = self.agent4.run(candidate, metric)
                record = IterationRecord(
                    iteration=it, candidate=candidate,
                    metric=metric, decision=decision,
                )

                if decision.keep:
                    memory_bank_signals.append(factor_df)
                    append_jsonl(self.settings.successful_dataset_path, record.to_dict())
                    trace.success_examples.append(record.to_dict())
                else:
                    append_jsonl(self.settings.failed_dataset_path, record.to_dict())
                    trace.failure_examples.append(record.to_dict())

            save_trace_memory(self.settings.trace_memory_path, trace)
            save_fingerprint_store(self.settings.ast_fingerprints_path, fp_store)