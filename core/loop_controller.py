from __future__ import annotations

import time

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
        def _log(message: str) -> None:
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{ts}] {message}", flush=True)

        def _short(text: str, limit: int = 140) -> str:
            text = " ".join(str(text).split())
            if len(text) <= limit:
                return text
            return text[: limit - 3] + "..."

        _log(f"Loading OHLCV data from: {ohlcv_path}")
        panel = load_ohlcv_csv(ohlcv_path)
        _log(f"Loaded {len(panel)} rows across {panel['symbol'].nunique()} symbols")

        _log(f"Loading trace memory from: {self.settings.trace_memory_path}")
        trace = load_trace_memory(self.settings.trace_memory_path)
        total_iter = iterations or self.settings.iterations
        _log(f"Starting alpha mining loop: iterations={total_iter}, formulas_per_iteration={self.settings.formulas_per_iteration}")

        fp_store = load_fingerprint_store(self.settings.ast_fingerprints_path)

        memory_bank_signals: list[pd.DataFrame] = []

        for it in range(1, total_iter + 1):
            iter_start = time.perf_counter()
            _log(f"[Iter {it}/{total_iter}] Agent1 generating hypotheses...")
            hypotheses = self.agent1.run(
                trace,
                self.settings.formulas_per_iteration,
                temperature=self.settings.llm_temperature_agent1,
                used_primary_functions=fp_store.get("used_primary_functions", {}),
                factor_types=self.settings.factor_generation_types,
            )
            _log(f"[Iter {it}/{total_iter}] Agent1 done: hypotheses={len(hypotheses)}")
            for idx, hyp in enumerate(hypotheses, 1):
                _log(
                    f"[Iter {it}/{total_iter}] Agent1 output {idx}: "
                    f"primary_function={_short(hyp.primary_function, 40)} | "
                    f"hypothesis={_short(hyp.hypothesis)} | "
                    f"formula={_short(hyp.formula, 200)}"
                )
            if not hypotheses:
                _log(f"[Iter {it}/{total_iter}] No hypotheses generated, skipping iteration")
                save_fingerprint_store(self.settings.ast_fingerprints_path, fp_store)
                continue

            _log(f"[Iter {it}/{total_iter}] Agent2 validating/formalizing formulas...")
            formulas = self.agent2.run(
                hypotheses,
                len(hypotheses),
                temperature=self.settings.llm_temperature_agent2,
            )
            _log(f"[Iter {it}/{total_iter}] Agent2 done: formulas={len(formulas)}")
            for idx, item in enumerate(formulas, 1):
                _log(
                    f"[Iter {it}/{total_iter}] Agent2 output {idx}: "
                    f"formula={_short(item.formula, 200)} | "
                    f"hypothesis={_short(item.hypothesis)}"
                )
            if not formulas:
                _log(f"[Iter {it}/{total_iter}] No formulas returned, skipping iteration")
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

            _log(f"[Iter {it}/{total_iter}] Dedup done: candidates={len(candidates)}")

            if not candidates:
                _log(f"[Iter {it}/{total_iter}] All formulas were duplicates, skipping iteration")
                save_fingerprint_store(self.settings.ast_fingerprints_path, fp_store)
                continue

            filtered = self.prefilter.filter_batch(candidates)
            _log(f"[Iter {it}/{total_iter}] Prefilter done: kept={len(filtered)}")
            if not filtered:
                _log(f"[Iter {it}/{total_iter}] Prefilter removed all candidates, skipping iteration")
                save_fingerprint_store(self.settings.ast_fingerprints_path, fp_store)
                continue

            _log(f"[Iter {it}/{total_iter}] Agent3 code generation...")
            artifacts = self.agent3.run(filtered)
            valid_artifact_formulas = {artifact.formula for artifact in artifacts}
            _log(f"[Iter {it}/{total_iter}] Agent3 done: artifacts={len(artifacts)}")
            for idx, artifact in enumerate(artifacts, 1):
                _log(
                    f"[Iter {it}/{total_iter}] Agent3 output {idx}: "
                    f"function={artifact.function_name} | formula={_short(artifact.formula, 200)}"
                )

            evaluatable = [c for c in filtered if c.formula in valid_artifact_formulas]
            _log(f"[Iter {it}/{total_iter}] Evaluatable candidates={len(evaluatable)}")
            if not evaluatable:
                _log(f"[Iter {it}/{total_iter}] No evaluatable candidates, skipping iteration")
                save_fingerprint_store(self.settings.ast_fingerprints_path, fp_store)
                continue
            for idx, candidate in enumerate(evaluatable[: self.settings.formulas_per_iteration], 1):
                _log(f"[Iter {it}/{total_iter}] Evaluating candidate {idx}/{min(len(evaluatable), self.settings.formulas_per_iteration)}")
                try:
                    factor_df = eval_formula(candidate.formula, panel)

                    max_corr = check_orthogonality(factor_df, memory_bank_signals)
                    if max_corr >= 0.7:
                        _log(f"[Iter {it}/{total_iter}] Candidate {idx} skipped by orthogonality (max_corr={max_corr:.3f})")
                        continue

                    ic, rankic, icir = summarize_ic_metrics(factor_df, panel)
                    cv_folds = compute_time_split_cv_metrics(
                        factor_df,
                        panel,
                        splits=self.settings.cv_splits,
                    )
                    _log(
                        f"[Iter {it}/{total_iter}] Candidate {idx} metrics: "
                        f"IC={ic:.4f}, RankIC={rankic:.4f}, ICIR={icir:.4f}, CV folds={len(cv_folds)}"
                    )

                except Exception as exc:
                    _log(f"[Iter {it}/{total_iter}] Candidate {idx} execution error: {exc}")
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
                _log(
                    f"[Iter {it}/{total_iter}] Agent4 result candidate {idx}: "
                    f"decision={'KEEP' if decision.keep else 'REJECT'} | "
                    f"full_timeline IC={ic:.4f}, RankIC={rankic:.4f}, ICIR={icir:.4f} | "
                    f"reason={_short(decision.reason, 220)}"
                )
                record = IterationRecord(
                    iteration=it, candidate=candidate,
                    metric=metric, decision=decision,
                )

                if decision.keep:
                    memory_bank_signals.append(factor_df)
                    append_jsonl(self.settings.successful_dataset_path, record.to_dict())
                    trace.success_examples.append(record.to_dict())
                    _log(f"[Iter {it}/{total_iter}] Candidate {idx} accepted")
                else:
                    append_jsonl(self.settings.failed_dataset_path, record.to_dict())
                    trace.failure_examples.append(record.to_dict())
                    _log(f"[Iter {it}/{total_iter}] Candidate {idx} rejected")

            save_trace_memory(self.settings.trace_memory_path, trace)
            save_fingerprint_store(self.settings.ast_fingerprints_path, fp_store)
            elapsed = time.perf_counter() - iter_start
            _log(f"[Iter {it}/{total_iter}] Completed in {elapsed:.2f}s")

        _log("Alpha mining loop finished")