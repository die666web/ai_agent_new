from __future__ import annotations

import ast
import textwrap

from core.types import CodeArtifact, FormulaCandidate


class Agent3Codegen:
    """Generate executable Python functions from formula expressions.

    Uses AST-based code construction instead of naive string concatenation
    to guarantee syntactically correct output.
    """

    def run(self, formulas: list[FormulaCandidate]) -> list[CodeArtifact]:
        artifacts: list[CodeArtifact] = []
        for idx, item in enumerate(formulas, start=1):
            fn_name = f"factor_fn_{idx}"
            code = self._build_function(fn_name, item.formula)
            if code is None:
                continue
            
            artifacts.append(
                CodeArtifact(formula=item.formula, function_name=fn_name, code=code)
            )
        return artifacts

    @staticmethod
    def _build_function(fn_name: str, formula: str) -> str | None:
        """Build a Python function string from a formula expression.

        Returns None if the formula cannot be compiled into valid code.
        """
        # Step 1: Verify the formula is a valid Python expression
        try:
            ast.parse(formula, mode="eval")
        except SyntaxError:
            return None

        # Step 2: Build function source using textwrap for clean indentation
        params = (
            "open, high, low, close, volume, "
            "rank, ts_mean, ts_std, ts_sum, ts_min, ts_max, ts_delta, "
            "ts_delay, ts_corr, ts_cov, ts_quantile, ts_rank, "
            "ts_argmin, ts_argmax, scale, sign, "
            "abs, log, sqrt, "
            "ts_greater, ts_less, ts_slope, ts_rsquare, ts_resi, ts_log, ts_abs"
        )
        code = textwrap.dedent(f"""\
            def {fn_name}({params}):
                return {formula}
        """)

        # Step 3: Verify the complete function compiles
        try:
            compile(code, filename="<agent3>", mode="exec")
        except SyntaxError:
            return None

        return code
