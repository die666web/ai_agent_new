from __future__ import annotations

import ast
import re

from core.types import FormulaCandidate
from filters.ast_complexity import ComplexityError, enforce_complexity

_ALLOWED_FIELDS = {"open", "high", "low", "close", "volume"}
_ALLOWED_FUNCS = {
    "rank", "ts_mean", "ts_std", "ts_sum",
    "ts_min", "ts_max", "ts_delta", "ts_delay",
    "ts_corr", "ts_cov", "ts_quantile", "ts_rank",
    "ts_argmin", "ts_argmax", "scale", "sign",
    "abs", "log", "sqrt",
    # New functions from Agent 1 prompt
    "ts_greater", "ts_less", "ts_slope", "ts_rsquare",
    "ts_resi", "ts_log", "ts_abs",
}
_ALL_ALLOWED = _ALLOWED_FIELDS | _ALLOWED_FUNCS

_QLIB_FIELD_RE = re.compile(r"\$(\w+)")
_QLIB_FUNC_MAP: dict[str, str] = {
    "Mean":     "ts_mean",
    "Std":      "ts_std",
    "Sum":      "ts_sum",
    "Min":      "ts_min",
    "Max":      "ts_max",
    "Ref":      "ts_delay",     # Ref($close, n) ≈ ts_delay(close, n)
    "Slope":    "ts_slope",     # now maps to proper rolling slope
    "Rsquare":  "ts_rsquare",   # now maps to proper rolling R²
    "Rank":     "rank",
    "Abs":      "abs",
    "Log":      "log",
    "Sqrt":     "sqrt",
    "Corr":     "ts_corr",
    "Cov":      "ts_cov",
    "Quantile": "ts_quantile",
    "IdxMax":   "ts_argmax",
    "IdxMin":   "ts_argmin",
    "Sign":     "sign",
    "Scale":    "scale",
    "Ts_Rank":  "ts_rank",
    "Greater":  "ts_greater",   # now convertible
    "Less":     "ts_less",      # now convertible
    "Resi":     "ts_resi",      # now convertible
}

_UNCONVERTIBLE_FUNCS: set[str] = set()  # All Qlib functions are now convertible


class FormulaPreFilter:
    """Sanitise, validate, and filter formula candidates before code-gen."""

    def __init__(
        self,
        max_depth: int = 12,
        max_nodes: int = 120,
        similarity_threshold: float = 0.75,
    ) -> None:
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.similarity_threshold = similarity_threshold

    def sanitize(self, formula: str) -> str:
        """Auto-fix common LLM output issues before validation."""
        text = formula.strip()
        text = re.sub(r"^```(?:python)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.rstrip("; \t\n\r")
        text = _QLIB_FIELD_RE.sub(r"\1", text)
        for qlib_name, runtime_name in _QLIB_FUNC_MAP.items():
            text = re.sub(rf"\b{qlib_name}\b", runtime_name, text)
        return text.strip()

    def validate(self, formula: str) -> tuple[bool, str]:
        """Check whether *formula* is a valid, executable expression."""
        if not formula or not formula.strip():
            return False, "Empty formula"

        for fn in _UNCONVERTIBLE_FUNCS:
            if re.search(rf"\b{fn}\b", formula):
                return False, f"Uses unconvertible Qlib function: {fn}"

        try:
            tree = ast.parse(formula, mode="eval")
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc.msg}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                if node.id.startswith("__"):
                    return False, f"Dunder name forbidden: {node.id}"
                if node.id not in _ALL_ALLOWED:
                    return False, f"Unknown symbol: {node.id}"
            if isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name):
                    return False, "Only simple function calls allowed"
                if node.func.id not in _ALLOWED_FUNCS:
                    return False, f"Function not in whitelist: {node.func.id}"

        _BANNED = (
            ast.Attribute, ast.Subscript, ast.Import, ast.ImportFrom,
            ast.Lambda, ast.Dict, ast.ListComp, ast.SetComp,
        )
        for node in ast.walk(tree):
            if isinstance(node, _BANNED):
                return False, f"Forbidden AST node: {type(node).__name__}"

        try:
            enforce_complexity(formula, self.max_depth, self.max_nodes)
        except (ComplexityError, SyntaxError) as exc:
            return False, f"Complexity: {exc}"

        return True, "OK"

    def filter_batch(
        self,
        candidates: list[FormulaCandidate],
    ) -> list[FormulaCandidate]:
        """Return candidates that pass sanitise + validate."""
        accepted: list[FormulaCandidate] = []

        for cand in candidates:
            original = cand.formula
            sanitized = self.sanitize(original)
            cand.formula = sanitized

            ok, reason = self.validate(sanitized)
            if not ok:
                continue

            accepted.append(cand)

        return accepted
