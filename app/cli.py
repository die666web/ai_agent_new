from __future__ import annotations

import argparse

from config.settings import FrameworkSettings
from core.loop_controller import AlphaMiningLoop


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the ai_agent_new alpha mining loop")
    parser.add_argument("--ohlcv", required=True, help="Path to OHLCV csv")
    parser.add_argument("--iterations", type=int, default=None, help="Override number of iterations")
    parser.add_argument("--model", "--openrouter-model", dest="model", default=None, help="Override OpenRouter model id")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    settings = FrameworkSettings.from_env()
    if args.model:
        settings.openrouter_model = args.model

    loop = AlphaMiningLoop(settings)
    loop.run(ohlcv_path=args.ohlcv, iterations=args.iterations)


if __name__ == "__main__":
    main()
