"""Unit tests for agents.agent3_codegen.agent.Agent3Codegen."""
from __future__ import annotations

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agents.agent3_codegen.agent import Agent3Codegen
from core.types import FormulaCandidate


agent3 = Agent3Codegen()


class TestAgent3Codegen:
    def test_simple_formula_produces_code(self):
        formulas = [
            FormulaCandidate(
                formula="rank(ts_delta(close, 1) * -1)",
                hypothesis="test",
                rationale="test",
            )
        ]
        artifacts = agent3.run(formulas)
        assert len(artifacts) == 1
        assert "def factor_fn_1" in artifacts[0].code
        # Code must compile
        compile(artifacts[0].code, "<test>", "exec")

    def test_complex_nested_formula(self):
        formulas = [
            FormulaCandidate(
                formula="rank((close - ts_mean(close, 10)) / (ts_std(close, 10) + 1e-6))",
                hypothesis="test",
                rationale="test",
            )
        ]
        artifacts = agent3.run(formulas)
        assert len(artifacts) == 1
        compile(artifacts[0].code, "<test>", "exec")

    def test_syntax_error_formula_skipped(self):
        formulas = [
            FormulaCandidate(
                formula="rank(close +)",  # SyntaxError
                hypothesis="test",
                rationale="test",
            )
        ]
        artifacts = agent3.run(formulas)
        assert len(artifacts) == 0

    def test_multiple_formulas_mixed(self):
        formulas = [
            FormulaCandidate(
                formula="rank(close)",
                hypothesis="h1",
                rationale="r1",
            ),
            FormulaCandidate(
                formula="rank(close + !!!)",  # invalid
                hypothesis="h2",
                rationale="r2",
            ),
            FormulaCandidate(
                formula="rank((high - low) / (close + 1e-6))",
                hypothesis="h3",
                rationale="r3",
            ),
        ]
        artifacts = agent3.run(formulas)
        assert len(artifacts) == 2
        assert artifacts[0].function_name == "factor_fn_1"
        assert artifacts[1].function_name == "factor_fn_3"

    def test_empty_formula_skipped(self):
        formulas = [
            FormulaCandidate(formula="", hypothesis="test", rationale="test"),
        ]
        artifacts = agent3.run(formulas)
        assert len(artifacts) == 0

    def test_generated_code_is_executable(self):
        """Verify generated code can actually be exec'd and called."""
        import pandas as pd
        from quant.formula_runtime import (
            rank, ts_mean, ts_std, ts_sum, ts_min, ts_max, ts_delta,
        )
        import numpy as np

        formulas = [
            FormulaCandidate(
                formula="rank(ts_mean(close, 5) - ts_mean(close, 20))",
                hypothesis="test",
                rationale="test",
            )
        ]
        artifacts = agent3.run(formulas)
        assert len(artifacts) == 1

        # Execute the generated code
        ns: dict = {}
        exec(artifacts[0].code, ns)
        fn = ns["factor_fn_1"]

        # Call with dummy pandas data
        n = 30
        close = pd.Series(np.random.randn(n).cumsum() + 100)
        result = fn(
            open=close, high=close + 1, low=close - 1,
            close=close, volume=pd.Series(np.random.rand(n) * 1000),
            rank=rank, ts_mean=ts_mean, ts_std=ts_std,
            ts_sum=ts_sum, ts_min=ts_min, ts_max=ts_max,
            ts_delta=ts_delta, abs=abs, log=np.log, sqrt=np.sqrt,
        )
        assert len(result) == n


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
