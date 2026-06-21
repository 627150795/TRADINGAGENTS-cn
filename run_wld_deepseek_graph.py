from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

from cli.main import save_report_to_disk
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph


ROOT = Path(__file__).resolve().parent
REPORT_OUT = ROOT / "reports" / "WLD-USD_deepseek_graph_smoke"


def build_config() -> dict:
    config = DEFAULT_CONFIG.copy()
    config.update(
        {
            "llm_provider": "openai_compatible",
            "backend_url": "https://api.siliconflow.cn/v1",
            "deep_think_llm": "deepseek-ai/DeepSeek-V4-Flash",
            "quick_think_llm": "deepseek-ai/DeepSeek-V4-Flash",
            "output_language": "Chinese",
            "checkpoint_enabled": False,
            "max_debate_rounds": 0,
            "max_risk_discuss_rounds": 0,
            "max_recur_limit": 40,
            "analyst_concurrency_limit": 1,
            "news_article_limit": 0,
            "global_news_article_limit": 0,
        }
    )
    config["data_vendors"] = dict(config.get("data_vendors", {}))
    config["data_vendors"]["macro_data"] = "fred"
    return config


def main() -> None:
    os.environ["TRADINGAGENTS_LLM_PROVIDER"] = "openai_compatible"
    os.environ["TRADINGAGENTS_LLM_BACKEND_URL"] = "https://api.siliconflow.cn/v1"
    os.environ["TRADINGAGENTS_DEEP_THINK_LLM"] = "deepseek-ai/DeepSeek-V4-Flash"
    os.environ["TRADINGAGENTS_QUICK_THINK_LLM"] = "deepseek-ai/DeepSeek-V4-Flash"
    os.environ["TRADINGAGENTS_OUTPUT_LANGUAGE"] = "Chinese"
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"

    api_key = os.environ.get("OPENAI_COMPATIBLE_API_KEY") or os.environ.get("SILICONFLOW_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_COMPATIBLE_API_KEY is not set")
    os.environ["OPENAI_COMPATIBLE_API_KEY"] = api_key

    trade_date = dt.datetime.now().strftime("%Y-%m-%d")
    print(json.dumps({"stage": "start", "ticker": "WLD-USD", "date": trade_date}, ensure_ascii=False))

    graph = TradingAgentsGraph(
        selected_analysts=["market"],
        debug=False,
        config=build_config(),
    )
    final_state, decision = graph.propagate("WLD-USD", trade_date, asset_type="crypto")

    report_file = save_report_to_disk(final_state, "WLD-USD", REPORT_OUT)
    print(
        json.dumps(
            {
                "stage": "done",
                "decision": decision,
                "report": str(report_file),
                "bytes": report_file.stat().st_size,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
