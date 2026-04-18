from __future__ import annotations

from langchain_core.prompts import PromptTemplate

from core.types import HypothesisItem, TraceMemory
from llm.openrouter_client import OpenRouterLLM, parse_json_object


_PROMPT = PromptTemplate.from_template(
    """
You are Agent 1 for quantitative alpha research.
Generate exactly {count} novel market hypotheses based on fundamental market dynamics.
You MUST be creative and explore DIFFERENT market realms such as:
- Trend persistence & Breakouts
- Mean reversion & Overreaction
- Liquidity & Volume Profile
- Volatility compression/expansion
- Market Microstructure (shadows, close locations)

## MANDATORY: math_skeleton field
For EACH hypothesis you MUST provide a `math_skeleton` — an ABSTRACT structural blueprint
showing the primary operator and argument slots. Use placeholder names (e.g. `price_var`,
`vol_var`) instead of real OHLCV names. Do NOT write the full formula, just the skeleton.
Examples of valid skeletons:
  "ts_corr(price_momentum, volume_change, n)"
  "ts_argmax(high_var, n) / n * sign(ts_delta(vol_var, m))"
  "ts_std(price_var, n) / (ts_mean(price_var, n) + 1e-6)"
  "ts_rank(price_var, n) - ts_rank(price_var, m)"
  "ts_cov(return_var, vol_var, n) * sign(trend_var)"

## MANDATORY: primary_function field
State the SINGLE most important ts_* function used in the skeleton (e.g. "ts_corr").

## Function Assignment Mandate (ANTI-LAZINESS):
You MUST assign a DIFFERENT primary function to each hypothesis. Rotate through:
  ts_corr, ts_cov, ts_argmax, ts_argmin, ts_rank, ts_std, ts_delta, ts_delay, ts_quantile
Do NOT assign the same primary_function to two items in the same output.

## Overused Functions (avoid these unless truly warranted):
{overused_functions_hint}

## STRICT DIVERSITY MANDATES:
1. NO STRUCTURAL CLONES: Each `math_skeleton` MUST use a fundamentally different primary operator.
2. NO LAZY SWAPS: Changing `high` to `low` or 10 to 20 is NOT a novel hypothesis.
3. ANTI-COPY: Do NOT repeat mathematical logic found in recent success hints unless the mechanism is clearly different.

## Allowed functions for skeletons:
  rank, ts_mean, ts_std, ts_sum, ts_min, ts_max, ts_delta, ts_delay,
  ts_corr, ts_cov, ts_quantile, ts_rank, ts_argmin, ts_argmax, scale, sign, abs, log, sqrt

## Allowed OHLCV fields (for skeletons use abstract placeholders):
  close, open, high, low, volume

Recent success hints:
{success_hints}

Return strict JSON with schema:
{{"items":[{{"hypothesis":"...","rationale":"...","math_skeleton":"ts_corr(price_momentum, volume_change, 10)","primary_function":"ts_corr","observable_data_behavior":"Describe how price/volume conceptually move without writing actual math formulas...","theme_mode":"creative","themes":["<Your generated theme name>"],"source_features":["<Your generated key concept>"]}}]}}
""".strip()
)


def _fallback(count: int) -> list[HypothesisItem]:
    base = [
        ("Short-term reversal after abnormal volume spikes", "Order flow overreaction often mean-reverts in liquid names.", "ts_corr(price_var, volume_var, n) * -1", "ts_corr"),
        ("Breakout continuation after volatility compression", "Compressed ranges can release into trend via delayed information diffusion.", "ts_std(price_var, n) / (ts_mean(price_var, m) + 1e-6)", "ts_std"),
        ("Intraday range expansion predicts next-day drift", "Range captures informed trading intensity and inventory pressure.", "ts_argmax(high_var, n) / n * sign(ts_delta(price_var, 1))", "ts_argmax"),
        ("Gap fade in crowded momentum baskets", "Overnight sentiment shocks can overshoot fair value and partially revert.", "ts_rank(price_var, n) - ts_rank(price_var, m)", "ts_rank"),
        ("Volume-confirmed pullback entry", "Pullbacks on low liquidity with rising participation can resume primary trend.", "ts_cov(return_var, vol_var, n)", "ts_cov"),
    ]
    out = []
    for i in range(count):
        h, r, sk, pf = base[i % len(base)]
        out.append(HypothesisItem(hypothesis=h, rationale=r, math_skeleton=sk, primary_function=pf))
    return out


class Agent1Hypothesis:
    def __init__(self, llm: OpenRouterLLM) -> None:
        self.llm = llm

    def run(
        self,
        trace: TraceMemory,
        count: int,
        temperature: float | None = None,
        used_primary_functions: dict[str, int] | None = None,
    ) -> list[HypothesisItem]:
        success_hints = "\n".join(str(x) for x in trace.success_examples[-5:])

        # Build overused function hint
        if used_primary_functions:
            sorted_funcs = sorted(used_primary_functions.items(), key=lambda x: -x[1])
            top_overused = [f"{fn} (used {cnt}x)" for fn, cnt in sorted_funcs[:3] if cnt >= 3]
            if top_overused:
                overused_hint = "AVOID these (overused): " + ", ".join(top_overused)
            else:
                overused_hint = "No significantly overused functions yet."
        else:
            overused_hint = "No usage data available yet."

        raw = self.llm.complete_from_template(
            _PROMPT,
            {
                "count": count,
                "success_hints": success_hints,
                "overused_functions_hint": overused_hint,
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
            suggested_math_logic = item.get("suggested_math_logic", "")
            math_skeleton = item.get("math_skeleton", "")
            primary_function = item.get("primary_function", "")
            theme_mode = item.get("theme_mode")
            themes = item.get("themes")
            source_features = item.get("source_features")
            if isinstance(hyp, str) and isinstance(rationale, str):
                parsed.append(
                    HypothesisItem(
                        hypothesis=hyp.strip(),
                        rationale=rationale.strip(),
                        suggested_math_logic=suggested_math_logic.strip() if isinstance(suggested_math_logic, str) else "",
                        math_skeleton=math_skeleton.strip() if isinstance(math_skeleton, str) else "",
                        primary_function=primary_function.strip() if isinstance(primary_function, str) else "",
                        theme_mode=theme_mode.strip() if isinstance(theme_mode, str) else "",
                        themes=[x.strip() for x in themes if isinstance(x, str)] if isinstance(themes, list) else [],
                        source_features=[x.strip() for x in source_features if isinstance(x, str)]
                        if isinstance(source_features, list)
                        else [],
                    )
                )
        return parsed[:count]
