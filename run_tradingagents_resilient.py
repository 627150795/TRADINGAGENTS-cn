from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import traceback
from pathlib import Path
from textwrap import shorten

from langchain_core.messages import HumanMessage, SystemMessage

from tradingagents.agents.utils.agent_utils import (
    get_global_news,
    get_indicators,
    get_macro_indicators,
    get_news,
    get_prediction_markets,
    get_stock_data,
    get_verified_market_snapshot,
)
from tradingagents.dataflows.config import set_config
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.llm_clients import create_llm_client


ROOT = Path(__file__).resolve().parent
REPORT_OUTPUT_ROOT = Path(os.getenv("TRADINGAGENTS_RESULTS_DIR", r"D:\Codex\TradingAgents"))
DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4-Flash"
DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"


def normalize_ticker(raw: str, asset_type: str) -> str:
    ticker = raw.strip().upper()
    if not ticker:
        raise SystemExit("No ticker entered. Cancelled.")

    common_crypto = {
        "BTC", "ETH", "SOL", "WLD", "BNB", "XRP", "DOGE", "ADA", "AVAX",
        "LINK", "DOT", "TRX", "TON", "SUI", "APT", "ARB", "OP", "LTC",
        "BCH", "UNI", "AAVE", "PEPE", "SHIB",
    }
    should_append_usd = (
        asset_type == "crypto"
        or (asset_type == "auto" and ticker in common_crypto)
    )
    if should_append_usd and "-" not in ticker and "." not in ticker:
        return f"{ticker}-USD"
    return ticker


def infer_asset_type(ticker: str, requested: str) -> str:
    if requested in {"crypto", "stock"}:
        return requested
    return "crypto" if ticker.endswith("-USD") else "stock"


def build_config() -> dict:
    config = DEFAULT_CONFIG.copy()
    config.update(
        {
            "llm_provider": "openai_compatible",
            "backend_url": DEFAULT_BASE_URL,
            "deep_think_llm": DEFAULT_MODEL,
            "quick_think_llm": DEFAULT_MODEL,
            "output_language": "Chinese",
            "checkpoint_enabled": False,
            "max_debate_rounds": 0,
            "max_risk_discuss_rounds": 0,
            "max_recur_limit": 40,
            "analyst_concurrency_limit": 1,
            "news_article_limit": 8,
            "global_news_article_limit": 5,
        }
    )
    return config


def looks_like_error(text: str) -> bool:
    lowered = text.lower()
    markers = (
        "error fetching",
        "too many requests",
        "rate limited",
        "not configured",
        "unavailable",
        "no market data",
        "macro_data_unavailable",
        "timed out",
        "connection error",
    )
    return any(marker in lowered for marker in markers)


def run_step(name: str, fn, errors: list[dict]) -> str:
    try:
        value = fn()
        if value is None or str(value).strip() == "":
            raise RuntimeError("empty result")
        text = str(value)
        if looks_like_error(text):
            errors.append(
                {
                    "section": name,
                    "error_type": "ToolReturnedError",
                    "error": shorten(text.replace("\n", " "), width=260),
                    "traceback": "",
                }
            )
        return text
    except Exception as exc:  # noqa: BLE001 - each failed module is disclosed.
        errors.append(
            {
                "section": name,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(limit=6),
            }
        )
        return ""


def trim_block(text: str, limit: int = 6000) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "\n\n...[已截断，原始工具输出较长]..."


def evidence_for_llm(evidence: dict[str, str]) -> str:
    limits = {
        "market_data": 1800,
        "verified_market_snapshot": 2800,
        "technical_indicators": 2600,
        "asset_news": 900,
        "global_news": 900,
        "prediction_markets": 1800,
        "macro_context": 900,
    }
    parts = []
    for key, value in evidence.items():
        if not value:
            continue
        parts.append(f"## {key}\n{trim_block(value, limits.get(key, 1200))}")
    return "\n\n".join(parts)


def collect_evidence(ticker: str, trade_date: str, asset_type: str, errors: list[dict]) -> dict[str, str]:
    start_date = (dt.datetime.strptime(trade_date, "%Y-%m-%d") - dt.timedelta(days=60)).strftime("%Y-%m-%d")
    evidence: dict[str, str] = {}

    evidence["market_data"] = run_step(
        "market_data",
        lambda: get_stock_data.invoke(
            {"symbol": ticker, "start_date": start_date, "end_date": trade_date}
        ),
        errors,
    )
    evidence["verified_market_snapshot"] = run_step(
        "verified_market_snapshot",
        lambda: get_verified_market_snapshot.invoke(
            {"symbol": ticker, "curr_date": trade_date, "look_back_days": 45}
        ),
        errors,
    )
    indicator_names = [
        "close_10_ema",
        "close_50_sma",
        "close_200_sma",
        "macd",
        "macds",
        "macdh",
        "rsi",
        "boll",
        "boll_ub",
        "boll_lb",
        "atr",
        "vwma",
    ]
    evidence["technical_indicators"] = run_step(
        "technical_indicators",
        lambda: "\n\n".join(
            get_indicators.invoke(
                {
                    "symbol": ticker,
                    "indicator": indicator,
                    "curr_date": trade_date,
                    "look_back_days": 45,
                }
            )
            for indicator in indicator_names
        ),
        errors,
    )
    evidence["asset_news"] = run_step(
        "asset_news",
        lambda: get_news.invoke(
            {"ticker": ticker, "start_date": start_date, "end_date": trade_date}
        ),
        errors,
    )
    evidence["global_news"] = run_step(
        "global_news",
        lambda: get_global_news.invoke(
            {"curr_date": trade_date, "look_back_days": 7, "limit": 8}
        ),
        errors,
    )
    evidence["prediction_markets"] = run_step(
        "prediction_markets",
        lambda: "\n\n".join(
            get_prediction_markets.invoke({"topic": topic, "limit": 5})
            for topic in (
                ticker,
                "crypto market" if asset_type == "crypto" else "stock market",
                "Federal Reserve rates",
            )
        ),
        errors,
    )
    evidence["macro_context"] = run_step(
        "macro_context",
        lambda: "\n\n".join(
            get_macro_indicators.invoke({"indicator": indicator, "curr_date": trade_date})
            for indicator in ("cpi", "fed_funds_rate", "10y_treasury", "vix")
        ),
        errors,
    )
    return evidence


def summarize_with_llm(
    ticker: str,
    trade_date: str,
    asset_type: str,
    evidence: dict[str, str],
    errors: list[dict],
) -> str:
    api_key = os.environ.get("OPENAI_COMPATIBLE_API_KEY") or os.environ.get("SILICONFLOW_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_COMPATIBLE_API_KEY is not set")
    os.environ["OPENAI_COMPATIBLE_API_KEY"] = api_key

    llm = create_llm_client(
        provider="openai_compatible",
        model=DEFAULT_MODEL,
        base_url=DEFAULT_BASE_URL,
        timeout=180,
        max_retries=1,
    ).get_llm()
    evidence_text = evidence_for_llm(evidence)
    missing = "\n".join(f"- {e['section']}: {e['error_type']} - {e['error']}" for e in errors)
    messages = [
        SystemMessage(
            content=(
                "你是 TradingAgents 的稳健报告生成器。请用中文输出，风格接近官方完整报告，"
                "即使部分数据源缺失，也要保持报告结构完整、分析充分，并清楚披露缺失项。"
                "只能基于提供的证据推理，不要编造具体新闻、链上数据或宏观数值。"
            )
        ),
        HumanMessage(
            content=(
                f"资产：{ticker}\n"
                f"资产类型：{asset_type}\n"
                f"分析日期：{trade_date}\n\n"
                "请生成接近 TradingAgents 官方完整输出的报告，至少包含这些一级章节：\n"
                "I. Analyst Team Reports：市场/技术、新闻与情绪、宏观与预测市场。缺失处要说明。\n"
                "II. Research Team Decision：分别写 Bull Case、Bear Case、Research Manager 综合判断。\n"
                "III. Trading Team Plan：给出操作倾向、关键价位、触发条件、仓位/等待策略。\n"
                "IV. Risk Management Team Decision：激进、中性、保守三种风险视角。\n"
                "V. Portfolio Manager Decision：最终结论、置信度、主要依据。\n"
                "VI. Missing Data And Reliability：列出所有缺失项、跳过原因、对结论的影响。\n\n"
                "不要因为某些接口失败就缩短报告；需要用已有行情、技术指标和快照做充分分析。"
                "目标长度：至少 2500 个中文字符，但避免粘贴大段原始 CSV。"
                "如果证据不足，降低置信度，而不是省略章节。\n\n"
                f"可用证据：\n{evidence_text}\n\n"
                f"已缺失/跳过项：\n{missing or '- 无'}"
            )
        ),
    ]
    response = llm.invoke(messages)
    return getattr(response, "content", str(response))


def deterministic_report(
    ticker: str,
    trade_date: str,
    asset_type: str,
    evidence: dict[str, str],
    errors: list[dict],
) -> str:
    ok_sections = [key for key, value in evidence.items() if value]
    missing_lines = [
        f"- {e['section']}: {e['error_type']} - {e['error']}" for e in errors
    ]
    evidence_parts = []
    for key, value in evidence.items():
        if not value:
            continue
        evidence_parts.append(f"### {key}\n\n```text\n{trim_block(value, 5000)}\n```")

    return "\n\n".join(
        [
            f"# Trading Analysis Report: {ticker}",
            f"Generated: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Asset type: {asset_type}",
            "Mode: resilient fallback; failed modules are skipped and disclosed.",
            "## I. Analyst Team Reports",
            "### Market / Technical Analyst",
            "市场、快照和指标数据如下。若部分指标缺失，请以 Missing Data And Reliability 章节为准。",
            "\n\n".join(evidence_parts) if evidence_parts else "没有成功获取到可用证据。",
            "### News And Sentiment Analyst",
            "新闻/情绪模块如果不可用，不会阻止报告生成；缺失原因见后文。没有证据时不编造新闻结论。",
            "### Macro And Prediction Markets Analyst",
            "宏观与预测市场模块如果不可用，不会阻止报告生成；缺失原因见后文。没有证据时不编造宏观数值。",
            "## II. Research Team Decision",
            "### Bull Case",
            "基于已获取的行情和技术证据，若价格位于关键均线之上、成交量配合、动量指标未明显转空，则保留偏多观察理由。",
            "### Bear Case",
            "若价格接近上轨、动量衰减、放量回落，或新闻/宏观/链上证据缺失，则需要降低置信度并防范回撤。",
            "### Research Manager",
            "综合判断必须以可用证据为边界；缺失数据越多，最终结论越应偏谨慎。",
            "## III. Trading Team Plan",
            "在缺失新闻、宏观或情绪证据时，不应给出激进交易指令。更合适的计划是等待关键支撑/阻力或动量指标确认。",
            "## IV. Risk Management Team Decision",
            "### Aggressive View",
            "只在技术趋势继续确认时考虑小仓位试探。",
            "### Neutral View",
            "等待更多数据，尤其是新闻、宏观和下一交易日价格确认。",
            "### Conservative View",
            "若缺失项集中在新闻、宏观、情绪或实时行情，应避免重仓。",
            "## V. Portfolio Manager Decision",
            "最终结论：在证据不足时默认谨慎。具体方向需要结合上方可用证据人工复核。",
            f"成功模块：{', '.join(ok_sections) if ok_sections else '无'}",
            "## VI. Missing Data And Reliability",
            "\n".join(missing_lines) if missing_lines else "无。",
            "## Disclaimer",
            "本报告不是投资建议，仅用于研究和系统排查。",
        ]
    )


def write_report(
    ticker: str,
    trade_date: str,
    report: str,
    evidence: dict[str, str],
    errors: list[dict],
) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = ticker.replace("/", "_").replace("\\", "_")
    out_dir = REPORT_OUTPUT_ROOT / "resilient" / f"{safe}-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "complete_report.md"
    report_path.write_text(report, encoding="utf-8")
    (out_dir / "evidence.json").write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "missing_or_errors.json").write_text(
        json.dumps(errors, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    latest_dir = REPORT_OUTPUT_ROOT / "resilient_latest"
    latest_dir.mkdir(parents=True, exist_ok=True)
    (latest_dir / "last_report_path.txt").write_text(str(report_path), encoding="utf-8")
    (latest_dir / "complete_report.md").write_text(report, encoding="utf-8")
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description="TradingAgents resilient report runner")
    parser.add_argument("ticker", nargs="?", help="Ticker, e.g. AAPL, 0700.HK, WLD, or WLD-USD")
    parser.add_argument("--asset-type", default="auto", choices=["auto", "crypto", "stock"])
    parser.add_argument("--date", default=dt.datetime.now().strftime("%Y-%m-%d"))
    args = parser.parse_args()

    ticker_raw = args.ticker or input("Ticker / symbol (e.g. AAPL, 0700.HK, WLD-USD): ").strip()
    ticker = normalize_ticker(ticker_raw, args.asset_type)
    asset_type = infer_asset_type(ticker, args.asset_type)
    trade_date = args.date

    os.environ["TRADINGAGENTS_LLM_PROVIDER"] = "openai_compatible"
    os.environ["TRADINGAGENTS_LLM_BACKEND_URL"] = DEFAULT_BASE_URL
    os.environ["TRADINGAGENTS_DEEP_THINK_LLM"] = DEFAULT_MODEL
    os.environ["TRADINGAGENTS_QUICK_THINK_LLM"] = DEFAULT_MODEL
    os.environ["TRADINGAGENTS_OUTPUT_LANGUAGE"] = "Chinese"
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    set_config(build_config())

    errors: list[dict] = []

    print(json.dumps({"stage": "start", "ticker": ticker, "date": trade_date}, ensure_ascii=False))
    evidence = collect_evidence(ticker, trade_date, asset_type, errors)

    try:
        body = summarize_with_llm(ticker, trade_date, asset_type, evidence, errors)
        report = "\n\n".join(
            [
                f"# Trading Analysis Report: {ticker}",
                f"Generated: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                f"Model: SiliconFlow / {DEFAULT_MODEL}",
                "Mode: resilient; failed data sources are skipped and disclosed.",
                body,
                "## Missing Data And Reliability",
                "\n".join(f"- {e['section']}: {e['error_type']} - {e['error']}" for e in errors) or "无。",
                "## Disclaimer",
                "本报告不是投资建议，仅用于研究和系统排查。",
            ]
        )
    except Exception as exc:  # noqa: BLE001
        errors.append(
            {
                "section": "llm_summary",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(limit=6),
            }
        )
        report = deterministic_report(ticker, trade_date, asset_type, evidence, errors)

    report_path = write_report(ticker, trade_date, report, evidence, errors)
    print(
        json.dumps(
            {
                "stage": "done",
                "ticker": ticker,
                "report": str(report_path),
                "bytes": report_path.stat().st_size,
                "missing_or_errors": [
                    {
                        "section": e["section"],
                        "error_type": e["error_type"],
                        "error": shorten(e["error"], width=160),
                    }
                    for e in errors
                ],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
