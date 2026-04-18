from __future__ import annotations

from langchain_core.prompts import PromptTemplate

from core.types import FormulaCandidate, HypothesisItem
from llm.openrouter_client import OpenRouterLLM, parse_json_object

_PROMPT = PromptTemplate.from_template(
    """
You are Agent 2 for quantitative alpha research.
Convert each hypothesis into exactly one OHLCV-only mathematical factor formula.
You MUST generate EXACTLY {count} formulas corresponding to the {count} input hypotheses.

## Allowed fields (use exactly these names, NO $ prefix):
  open, high, low, close, volume

## Allowed functions (with signatures):
  rank(x)          - cross-sectional percentile rank
  ts_mean(x, n)    - rolling mean over n bars
  ts_std(x, n)     - rolling standard deviation over n bars
  ts_sum(x, n)     - rolling sum over n bars
  ts_min(x, n)     - rolling minimum over n bars
  ts_max(x, n)     - rolling maximum over n bars
  ts_delta(x, n)   - difference: x - x_shifted_by_n
  ts_delay(x, n)   - value of x, n bars ago
  ts_corr(x, y, n) - rolling 2-variable correlation over n bars
  ts_cov(x, y, n)  - rolling 2-variable covariance over n bars
  ts_quantile(x, n, q) - rolling quantile q (0 to 1) over n bars
  ts_rank(x, n)    - rolling rank (pct) over n bars
  ts_argmin(x, n)  - index of rolling min over n bars
  ts_argmax(x, n)  - index of rolling max over n bars
  scale(x)         - cross-sectional scaling: x / sum(abs(x))
  sign(x)          - +1 if x > 0 else -1
  abs(x)           - absolute value
  log(x)           - natural logarithm
  sqrt(x)          - square root

## GOOD formula examples (ADVANCED QUANT LOGIC - AIM FOR DIVERSITY):
  rank((close - ts_mean(close, 20)) / (ts_std(close, 20) + 1e-6)) * rank(volume / (ts_mean(volume, 20) + 1e-6))
  rank(ts_corr(ts_delta(close, 1), log(volume + 1e-6), 10)) * -1
  rank(ts_delta(ts_rank(close, 10), 3))
  rank((high - low) / (ts_mean(high - low, 20) + 1e-6)) * sign(close - ts_delay(close, 1))
  rank(ts_argmax(high, 20) / 20)

## BAD patterns (DO NOT USE):
  $close, $open, $volume    → use: close, open, volume (no dollar sign)
  Ref($close, 5)            → use: ts_delay(close, 5)
  Mean($close, 5)           → use: ts_mean(close, 5)
  Quantile($close, 30, 0.5) → use: ts_quantile(close, 30, 0.5)
  Corr($close, $volume, 5)  → use: ts_corr(close, volume, 5)
  IdxMax($close, 5)         → use: ts_argmax(close, 5)
  Std($close, 5)            → use: ts_std(close, 5)
  Greater(a, b)             → not available (use boolean > instead)
  Less(a, b)                → not available (use boolean < instead)
  Resi(a, b, n)             → not available

## Rules & STRICT MANDATES:
1. NOVELTY: DO NOT COPY THE 'GOOD formula examples'. They are for syntax demonstration only. You MUST generate NOVEL formulas translating the specific input hypothesis.
2. STRICT SYNTAX: Every formula MUST be a single-line Python expression using ONLY the allowed fields and functions above. DO NOT invent new functions.
3. COMPLEXITY MANDATE (ANTI-LAZINESS): You MUST NOT output overly simple formulas. You MUST combine at least TWO different concepts to create a statistical edge (e.g., multiply a Price condition by a Volume condition).
4. Z-SCORE MANDATE: Whenever your logic compares a value to its moving average, standardize it using rolling standard deviation to filter noise: `(x - ts_mean(x, n)) / (ts_std(x, n) + 1e-6)`.
5. ANTI-REDUNDANCY MANDATE (CRITICAL): You MUST use DIVERSE mathematical structures across the {count} formulas. DO NOT simply swap 'close' for 'high' or change lookback periods (e.g., 10 to 20) to create a new formula. You MUST utilize different core functions like ts_corr, ts_rank, ts_argmax across different items.
6. MEAN REVERSION FLIP: If the rationale implies mean reversion, overbought/oversold, exhaustion, or a pullback, you MUST multiply the final mathematical logic by -1 to properly reverse the signal.
7. SAFETY: Keep nesting depth <= 6 and total operators <= 15 for reliability. Always add +1e-6 or +1e-12 to denominators.

Hypotheses JSON:
{hypotheses}

{formula_hints}

Return strict JSON containing exactly {count} items:
{{"items":[{{"formula":"...","hypothesis":"...","rationale":"..."}}]}}
""".strip()
)

def _fallback_from_hypothesis(items: list[HypothesisItem]) -> list[FormulaCandidate]:
    fallback_formulas = [
        "rank(ts_delta(close, 1) * -1)",
        "rank((close - ts_mean(close, 10)) / (ts_std(close, 10) + 1e-6))",
        "rank(ts_delta(volume, 3) * ts_delta(close, 1))",
        "rank((high - low) / (close + 1e-6))",
        "rank(ts_mean(close, 5) - ts_mean(close, 20))",
    ]
    out: list[FormulaCandidate] = []
    for idx, hyp in enumerate(items):
        out.append(
            FormulaCandidate(
                formula=fallback_formulas[idx % len(fallback_formulas)],
                hypothesis=hyp.hypothesis,
                rationale=hyp.rationale,
            )
        )
    return out


class Agent2Formula:
    def __init__(self, llm: OpenRouterLLM) -> None:
        self.llm = llm

    def run(
        self,
        hypotheses: list[HypothesisItem],
        count: int,
        temperature: float | None = None,
    ) -> list[FormulaCandidate]:
        raw = self.llm.complete_from_template(
            _PROMPT,
            {
                "count": count,
                "hypotheses": [h.__dict__ for h in hypotheses],
                "formula_hints": "",
            },
            temperature=temperature
        )
        data = parse_json_object(raw)
        items = data.get("items", []) if isinstance(data, dict) else []
        parsed: list[FormulaCandidate] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            formula = item.get("formula")
            hypothesis = item.get("hypothesis")
            rationale = item.get("rationale")
            if all(isinstance(x, str) for x in [formula, hypothesis, rationale]):
                parsed.append(
                    FormulaCandidate(
                        formula=formula.strip(),
                        hypothesis=hypothesis.strip(),
                        rationale=rationale.strip(),
                    )
                )

        if len(parsed) == 0:
            parsed = _fallback_from_hypothesis(hypotheses)
        
        # Trả về những gì có thể, không xóa đi nếu thiếu
        return parsed[:count]
