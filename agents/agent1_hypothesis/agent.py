from __future__ import annotations

from langchain_core.prompts import PromptTemplate

from core.types import HypothesisItem, TraceMemory
from llm.openrouter_client import OpenRouterLLM, parse_json_object

_PROMPT = PromptTemplate.from_template(
    """
You are Agent 1 for quantitative alpha research.
Generate exactly {count} novel market hypotheses with directly usable formula expressions.
You MUST be creative and explore DIFFERENT market realms and factor-generation directions.

## Factor Generation Types
Use `{types}` as the high-level generation directions. You should diversify across these types
so that the output hypotheses and formulas are structurally different and capture different
market mechanisms.

## Analysis of Effective Factors and Innovation Directions:
Below is a condensed CoT-style summary built from recent successful cases, explaining why
they work well.

Mini-Chain from Survivors (Observation → Cause → Fix):
{effective_CoT}

Based on these strengths, focus on incorporating similar principles in new factor creation.
Seek innovative methods to generate more efficient, robust, and adaptable factors, ensuring
they work well in diverse market conditions while avoiding look-ahead/leakage and redundancy.

## Analysis of Ineffective Factors and Innovation Directions:
Below is a condensed CoT-style summary built from recent failure cases, explaining why
they fail.

Mini-Chain from Failures (Observation → Cause → Fix):
{ineffective_CoT}

Based on these failures, focus on avoiding similar issues in new factor creation. Seek
innovative methods to generate more effective, robust, and adaptable factors, ensuring they
work well in diverse market conditions.

## STRICT DIVERSITY MANDATES:
1. NO STRUCTURAL CLONES: Each `formula` MUST use a fundamentally different primary operator
   or mechanism.
2. NO LAZY SWAPS: Changing `high` to `low` or 10 to 20 is NOT a novel factor.
3. ANTI-COPY: Do NOT repeat mathematical logic found in recent success hints unless the
   mechanism is clearly different.
4. TYPE COVERAGE: Use `{types}` to spread ideas across multiple factor families or research
   angles rather than clustering around one style.

## Allowed variables:
  close, open, high, low, volume

## Allowed functions:
    ts_greater
    ts_less
    ts_delay
    ts_mean
    ts_std
    ts_slope
    ts_rsquare
    ts_resi
    ts_max
    ts_min
    ts_quantile
    ts_rank
    ts_argmax
    ts_argmin
    ts_corr
    ts_log
    ts_sum
    ts_abs

## Formula Requirements:
1. Each formula must be directly usable and mathematically valid.
2. Each formula must be economically or behaviorally interpretable.
3. Each formula should aim to capture a distinct market mechanism.
4. Avoid look-ahead bias, leakage, and trivial restatements of raw price fields.
5. Prefer robust constructions over fragile one-step transforms.
6. Whenever comparing a variable to its historical central tendency, prefer normalized or
   scale-aware constructions where appropriate.
7. STRICT DIRECTIONALITY: All generated formulas MUST be constructed to have a positive correlation (positive Rank IC) with future forward returns. Higher factor values must strictly imply bullish predictions. (If a concept has a negative correlation, you must explicitly invert the formula, e.g., multiply by -1).
Recent success hints:
{success_hints}

Return strict JSON with schema:
{{"items":[{{"hypothesis":"...","rationale":"...","formula":"ts_corr(close / ts_delay(close, 1), log(volume + 1e-6), 10)","primary_function":"ts_corr","observable_data_behavior":"Describe how price/volume conceptually move without writing redundant explanation...","theme_mode":"creative","themes":["<Your generated theme name>"],"source_features":["<Your generated key concept>"]}}]}}
""".strip()
)
# _PROMPT = PromptTemplate.from_template(
#     """
# You are Agent 1 for quantitative alpha research.
# Generate exactly {count} novel market hypotheses based on fundamental market dynamics.
# You MUST be creative and explore DIFFERENT market realms such as:
# - Trend persistence & Breakouts
# - Mean reversion & Overreaction
# - Liquidity & Volume Profile
# - Volatility compression/expansion
# - Market Microstructure (shadows, close locations)

# ## MANDATORY: math_skeleton field
# For EACH hypothesis you MUST provide a `math_skeleton` — an ABSTRACT structural blueprint
# showing the primary operator and argument slots. Use placeholder names (e.g. `price_var`,
# `vol_var`) instead of real OHLCV names. Do NOT write the full formula, just the skeleton.
# Examples of valid skeletons:
#   "ts_corr(price_momentum, volume_change, n)"
#   "ts_argmax(high_var, n) / n * sign(ts_delta(vol_var, m))"
#   "ts_std(price_var, n) / (ts_mean(price_var, n) + 1e-6)"
#   "ts_rank(price_var, n) - ts_rank(price_var, m)"
#   "ts_cov(return_var, vol_var, n) * sign(trend_var)"

# ## MANDATORY: primary_function field
# State the SINGLE most important ts_* function used in the skeleton (e.g. "ts_corr").

# ## Function Assignment Mandate (ANTI-LAZINESS):
# You MUST assign a DIFFERENT primary function to each hypothesis. Rotate through:
#   ts_corr, ts_cov, ts_argmax, ts_argmin, ts_rank, ts_std, ts_delta, ts_delay, ts_quantile
# Do NOT assign the same primary_function to two items in the same output.

# ## Overused Functions (avoid these unless truly warranted):
# {overused_functions_hint}

# ## STRICT DIVERSITY MANDATES:
# 1. NO STRUCTURAL CLONES: Each `math_skeleton` MUST use a fundamentally different primary operator.
# 2. NO LAZY SWAPS: Changing `high` to `low` or 10 to 20 is NOT a novel hypothesis.
# 3. ANTI-COPY: Do NOT repeat mathematical logic found in recent success hints unless the mechanism is clearly different.

# ## Allowed functions for skeletons:
#   rank, ts_mean, ts_std, ts_sum, ts_min, ts_max, ts_delta, ts_delay,
#   ts_corr, ts_cov, ts_quantile, ts_rank, ts_argmin, ts_argmax, scale, sign, abs, log, sqrt

# ## Allowed OHLCV fields (for skeletons use abstract placeholders):
#   close, open, high, low, volume

# Recent success hints:
# {success_hints}

# Return strict JSON with schema:
# {{"items":[{{"hypothesis":"...","rationale":"...","math_skeleton":"ts_corr(price_momentum, volume_change, 10)","primary_function":"ts_corr","observable_data_behavior":"Describe how price/volume conceptually move without writing actual math formulas...","theme_mode":"creative","themes":["<Your generated theme name>"],"source_features":["<Your generated key concept>"]}}]}}
# """.strip()
# )


def _fallback(count: int) -> list[HypothesisItem]:
    base = [
        ("Short-term reversal after abnormal volume spikes", "Order flow overreaction often mean-reverts in liquid names.", "ts_corr(close / ts_delay(close, 1), volume, 10) * -1", "ts_corr"),
        ("Breakout continuation after volatility compression", "Compressed ranges can release into trend via delayed information diffusion.", "ts_std(close, 20) / (ts_mean(close, 20) + 1e-6)", "ts_std"),
        ("Intraday range expansion predicts next-day drift", "Range captures informed trading intensity and inventory pressure.", "ts_argmax(high, 20) / 20 * ts_slope(close, 10)", "ts_argmax"),
        ("Gap fade in crowded momentum baskets", "Overnight sentiment shocks can overshoot fair value and partially revert.", "ts_rank(close, 20) - ts_rank(close, 5)", "ts_rank"),
        ("Volume-confirmed pullback entry", "Pullbacks on low liquidity with rising participation can resume primary trend.", "ts_corr(close - ts_delay(close, 1), volume, 15)", "ts_corr"),
    ]
    out = []
    for i in range(count):
        h, r, f, pf = base[i % len(base)]
        out.append(HypothesisItem(hypothesis=h, rationale=r, formula=f, primary_function=pf))
    return out


class Agent1Hypothesis:
    def __init__(self, llm: OpenRouterLLM) -> None:
        self.llm = llm

    @staticmethod
    def _build_cot_summary(examples: list[dict], max_items: int = 5) -> str:
        """Build a condensed chain-of-thought summary from trace examples."""
        if not examples:
            return "No data available yet."
        selected = examples[-max_items:]
        lines: list[str] = []
        for ex in selected:
            candidate = ex.get("candidate", {})
            metric = ex.get("metric", {})
            formula = candidate.get("formula", "N/A")
            rationale = candidate.get("rationale", "N/A")
            ic = metric.get("ic", 0.0)
            rankic = metric.get("rankic", 0.0)
            icir = metric.get("icir", 0.0)
            decision = ex.get("decision", {})
            reason = decision.get("reason", "")
            lines.append(
                f"- Formula: {formula}\n"
                f"  Rationale: {rationale}\n"
                f"  Metrics: IC={ic:.4f}, RankIC={rankic:.4f}, ICIR={icir:.4f}\n"
                f"  Verdict: {reason}"
            )
        return "\n".join(lines) if lines else "No data available yet."

    def run(
        self,
        trace: TraceMemory,
        count: int,
        temperature: float | None = None,
        used_primary_functions: dict[str, int] | None = None,
        factor_types: list[str] | None = None,
    ) -> list[HypothesisItem]:
        success_hints = "\n".join(str(x) for x in trace.success_examples[-5:])

        # Build CoT summaries from trace memory
        effective_cot = self._build_cot_summary(trace.success_examples)
        ineffective_cot = self._build_cot_summary(trace.failure_examples)

        # Build factor generation types string
        types_str = ", ".join(factor_types) if factor_types else (
            "Trend & Momentum, Mean Reversion & Overreaction, "
            "Liquidity & Volume Profile, Volatility Dynamics, Market Microstructure"
        )

        raw = self.llm.complete_from_template(
            _PROMPT,
            {
                "count": count,
                "types": types_str,
                "effective_CoT": effective_cot,
                "ineffective_CoT": ineffective_cot,
                "success_hints": success_hints,
            },
            temperature=temperature
        )
        data = parse_json_object(raw)
        items = data.get("items", []) if isinstance(data, dict) else []
        parsed: list[HypothesisItem] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            hyp = item.get("hypothesis")
            rationale = item.get("rationale")
            formula = item.get("formula", "")
            suggested_math_logic = item.get("suggested_math_logic", "")
            math_skeleton = item.get("math_skeleton", "")
            primary_function = item.get("primary_function", "")
            observable_data_behavior = item.get("observable_data_behavior", "")
            theme_mode = item.get("theme_mode")
            themes = item.get("themes")
            source_features = item.get("source_features")
            if isinstance(hyp, str) and isinstance(rationale, str):
                parsed.append(
                    HypothesisItem(
                        hypothesis=hyp.strip(),
                        rationale=rationale.strip(),
                        formula=formula.strip() if isinstance(formula, str) else "",
                        suggested_math_logic=suggested_math_logic.strip() if isinstance(suggested_math_logic, str) else "",
                        math_skeleton=math_skeleton.strip() if isinstance(math_skeleton, str) else "",
                        primary_function=primary_function.strip() if isinstance(primary_function, str) else "",
                        observable_data_behavior=observable_data_behavior.strip() if isinstance(observable_data_behavior, str) else "",
                        theme_mode=theme_mode.strip() if isinstance(theme_mode, str) else "",
                        themes=[x.strip() for x in themes if isinstance(x, str)] if isinstance(themes, list) else [],
                        source_features=[x.strip() for x in source_features if isinstance(x, str)]
                        if isinstance(source_features, list)
                        else [],
                    )
                )
        return parsed[:count]
