from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

from cli.models import AnalystType
import cli.main as main


ROOT = Path(__file__).resolve().parent
REPORT_OUT = ROOT / "reports" / "WLD-USD_deepseek_market_smoke"


def selections() -> dict:
    today = dt.datetime.now().strftime("%Y-%m-%d")
    return {
        "ticker": "WLD-USD",
        "asset_type": "crypto",
        "analysis_date": today,
        "analysts": [AnalystType.MARKET],
        "research_depth": 1,
        "llm_provider": "openai_compatible",
        "backend_url": "https://api.siliconflow.cn/v1",
        "shallow_thinker": "deepseek-ai/DeepSeek-V4-Flash",
        "deep_thinker": "deepseek-ai/DeepSeek-V4-Flash",
        "google_thinking_level": None,
        "openai_reasoning_effort": None,
        "anthropic_effort": None,
        "output_language": "Chinese",
    }


def fake_prompt(text: str, default: str | None = None, **kwargs) -> str:
    if "Save report" in text:
        return "Y"
    if "Save path" in text:
        return str(REPORT_OUT)
    if "Display full report" in text:
        return "N"
    return default or ""


def main_run() -> None:
    os.environ["TRADINGAGENTS_LLM_PROVIDER"] = "openai_compatible"
    os.environ["TRADINGAGENTS_LLM_BACKEND_URL"] = "https://api.siliconflow.cn/v1"
    os.environ["TRADINGAGENTS_DEEP_THINK_LLM"] = "deepseek-ai/DeepSeek-V4-Flash"
    os.environ["TRADINGAGENTS_QUICK_THINK_LLM"] = "deepseek-ai/DeepSeek-V4-Flash"
    os.environ["TRADINGAGENTS_OUTPUT_LANGUAGE"] = "Chinese"
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"

    main.get_user_selections = selections
    main.typer.prompt = fake_prompt
    main.run_analysis(checkpoint=False)


if __name__ == "__main__":
    main_run()
