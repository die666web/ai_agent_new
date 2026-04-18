"""Unit tests for filters.formula_prefilter.FormulaPreFilter."""
from __future__ import annotations

import ast
import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from filters.formula_prefilter import FormulaPreFilter
from core.types import FormulaCandidate


pf = FormulaPreFilter(max_depth=12, max_nodes=120, similarity_threshold=0.75)


class TestSanitize:
    def test_dollar_prefix_removed(self):
        assert pf.sanitize("$close - $open") == "close - open"

    def test_qlib_mean_replaced(self):
        assert "ts_mean" in pf.sanitize("Mean(close, 5)")

    def test_qlib_std_replaced(self):
        assert "ts_std" in pf.sanitize("Std(close, 10)")

    def test_strip_code_fences(self):
        assert pf.sanitize("```python\nrank(close)\n```") == "rank(close)"

    def test_strip_trailing_semicolons(self):
        assert pf.sanitize("rank(close);") == "rank(close)"

    def test_combined_qlib_cleanup(self):
        result = pf.sanitize("Mean($close, 5) / Std($close, 5)")
        assert "$" not in result
        assert "Mean" not in result
        assert "ts_mean" in result

    def test_passthrough_clean_formula(self):
        f = "rank(ts_delta(close, 1) * -1)"
        assert pf.sanitize(f) == f


class TestValidate:
    def test_valid_simple(self):
        ok, _ = pf.validate("rank(ts_delta(close, 1) * -1)")
        assert ok

    def test_valid_complex(self):
        ok, _ = pf.validate(
            "rank((close - ts_mean(close, 10)) / (ts_std(close, 10) + 1e-6))"
        )
        assert ok

    def test_reject_empty(self):
        ok, reason = pf.validate("")
        assert not ok
        assert "Empty" in reason

    def test_reject_syntax_error(self):
        ok, reason = pf.validate("rank(close +)")
        assert not ok
        assert "SyntaxError" in reason

    def test_reject_unknown_symbol(self):
        ok, reason = pf.validate("rank(vwap)")
        assert not ok
        assert "Unknown symbol" in reason

    def test_reject_dunder(self):
        ok, reason = pf.validate("__import__('os')")
        assert not ok

    def test_reject_unconvertible_qlib(self):
        ok, reason = pf.validate("Greater(close, open)")
        assert not ok
        assert "unconvertible" in reason.lower() or "Greater" in reason

    def test_reject_attribute_access(self):
        ok, reason = pf.validate("close.mean()")
        assert not ok

    def test_reject_unlisted_function(self):
        ok, reason = pf.validate("my_custom_func(close, 5)")
        assert not ok
        assert "Unknown symbol" in reason or "whitelist" in reason.lower()

    def test_valid_all_functions(self):
        formulas = [
            "rank(close)",
            "ts_mean(close, 5)",
            "ts_std(close, 10)",
            "ts_sum(volume, 20)",
            "ts_min(low, 5)",
            "ts_max(high, 5)",
            "ts_delta(close, 1)",
            "abs(close - open)",
            "log(volume + 1)",
            "sqrt(high - low)",
        ]
        for f in formulas:
            ok, reason = pf.validate(f)
            assert ok, f"Expected valid: {f}, got reason={reason}"


# ── filter_batch (integration) ────────────────────────────────────────
class TestFilterBatch:
    def test_passes_valid_formulas(self):
        candidates = [
            FormulaCandidate(
                formula="rank(ts_delta(close, 1) * -1)",
                hypothesis="test",
                rationale="test rationale",
            ),
        ]
        result = pf.filter_batch(candidates)
        assert len(result) == 1

    def test_rejects_invalid_formulas(self):
        candidates = [
            FormulaCandidate(
                formula="Greater(close, open)",
                hypothesis="test",
                rationale="test rationale",
            ),
        ]
        result = pf.filter_batch(candidates)
        assert len(result) == 0

    def test_sanitizes_qlib_syntax(self):
        candidates = [
            FormulaCandidate(
                formula="rank(ts_mean($close, 10))",  # $close should be sanitized
                hypothesis="test",
                rationale="test rationale",
            ),
        ]
        result = pf.filter_batch(candidates)
        assert len(result) == 1
        assert "$" not in result[0].formula

    def test_mixed_batch(self):
        candidates = [
            FormulaCandidate(
                formula="rank(ts_delta(close, 1) * -1)",
                hypothesis="good",
                rationale="good rationale",
            ),
            FormulaCandidate(
                formula="Greater(close, open)",
                hypothesis="bad",
                rationale="bad rationale",
            ),
            FormulaCandidate(
                formula="rank((high - low) / (close + 1e-6))",
                hypothesis="good2",
                rationale="good2 rationale",
            ),
        ]
        result = pf.filter_batch(candidates)
        assert len(result) == 2
        assert all("Greater" not in c.formula for c in result)


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
