"""Minimal SellerSprite competitor-analysis demo runner."""

from __future__ import annotations

import asyncio
import os

from youni import ReportTask, build_sellersprite_competitor_agent, load_local_env

DEFAULT_PRODUCT_NAME = "wireless earbuds"
DEFAULT_PRODUCT_TYPE = "amazon competitor analysis"
DEFAULT_REPORT_REQUIREMENTS = "输出标准竞品分析报告"
DEFAULT_MARKETPLACE = "US"
DEFAULT_MONTH = "202602"
DEFAULT_TOP_N = 10
DEFAULT_NEW_PRODUCT = 3


async def main() -> None:
    load_local_env()

    if not os.getenv("OPENAI_API_KEY") and not os.getenv("REPORT_AGENT_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY or REPORT_AGENT_API_KEY in .env.local or env")
    if not os.getenv("SELLERSPRITE_MCP_BASE_URL"):
        raise RuntimeError("Set SELLERSPRITE_MCP_BASE_URL in .env.local or env")

    agent = build_sellersprite_competitor_agent()
    task = ReportTask(
        product_name=DEFAULT_PRODUCT_NAME,
        product_type=DEFAULT_PRODUCT_TYPE,
        report_requirements=DEFAULT_REPORT_REQUIREMENTS,
        extra_context={
            "marketplace": DEFAULT_MARKETPLACE,
            "keyword": DEFAULT_PRODUCT_NAME,
            "month": DEFAULT_MONTH,
            "topN": DEFAULT_TOP_N,
            "newProduct": DEFAULT_NEW_PRODUCT,
        },
    )

    async for event in agent.astream_report(task):
        if event["type"] == "metadata":
            print("Selected required tools:", event["data"]["selected_required_tools"])
            print()
            continue
        if event["type"] == "chunk":
            print(event["data"], end="", flush=True)

    print()


if __name__ == "__main__":
    asyncio.run(main())
