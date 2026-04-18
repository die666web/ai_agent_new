# AI Agent New

Standalone 4-agent quantitative alpha mining framework.

## Quick Start

1. Install deps:
   - `cd ai_agent_new`
   - `python -m venv .venv`
   - `.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt`
2. Configure env:
   - `OPENROUTER_API_KEY=<your_openrouter_api_key>`
   - `OPENROUTER_MODEL=openai/gpt-4.1`
   - `OPENROUTER_MAX_TOKENS=1024`
3. Run:
   - `.\\.venv\\Scripts\\python.exe -m app.cli --ohlcv data/data_price.csv --iterations 5`

## Workflow

1. Agent 1: hypothesis + economic rationale
2. Agent 2: formula generation from OHLCV operators
3. Non-LLM filters: AST complexity + structural similarity
4. Agent 3: python function generation
5. Non-LLM execution + IC/RankIC/ICIR metrics
6. Agent 4: keep/reject decision

Outputs are written to:

- `data/outputs/successful_dataset.jsonl`
- `data/outputs/failed_dataset.jsonl`
- `data/outputs/trace_memory.json`
