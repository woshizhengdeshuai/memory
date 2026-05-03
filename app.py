"""Gradio demo for memory compression, sentiment retention, and agents."""
from __future__ import annotations

import os
from typing import List, Sequence, Tuple

import gradio as gr
import pandas as pd

from agent_service import AgentService
from config import ALPHA, API_BASE_URL, API_KEY, API_MODEL, API_TIMEOUT, IMPORTANCE_THRESHOLD, MIN_SENTIMENT_FACTOR
from langgraph_agent import LangGraphAgentService
from memory_evaluator import MemoryEvaluator
from memory_manager import MemoryManager


def configure_openrouter():
    """Configure default OpenRouter-compatible endpoints."""
    os.environ.setdefault("SENTIMENT_API_BASE_URL", os.getenv("OPENROUTER_API_BASE_URL", "https://openrouter.ai/api/v1"))
    os.environ.setdefault("SENTIMENT_API_MODEL", os.getenv("SENTIMENT_API_MODEL_DEFAULT", "arcee-ai/trinity-large-preview:free"))
    os.environ.setdefault("SENTIMENT_API_ENABLED", "1")
    os.environ.setdefault("SENTIMENT_API_TIMEOUT", str(API_TIMEOUT))
    if not os.getenv("SENTIMENT_API_KEY"):
        os.environ["SENTIMENT_API_KEY"] = os.getenv("OPENROUTER_API_KEY", API_KEY)

    os.environ.setdefault("CHAT_API_BASE_URL", API_BASE_URL)
    os.environ.setdefault("CHAT_API_MODEL", API_MODEL)
    os.environ.setdefault("CHAT_API_ENABLED", "1")
    os.environ.setdefault("CHAT_API_TIMEOUT", str(API_TIMEOUT))
    if not os.getenv("CHAT_API_KEY"):
        os.environ["CHAT_API_KEY"] = os.getenv("OPENROUTER_API_KEY", API_KEY)


class MemorySystemDemo:
    def __init__(self):
        configure_openrouter()
        self.evaluator = MemoryEvaluator()
        self.manager = MemoryManager()
        self.agent = AgentService(self.manager)
        self.langgraph_agent = LangGraphAgentService(self.manager, self.evaluator)

    def _normalize_history_pairs(self, history):
        pairs = []
        pending_user = None
        for item in list(history or []):
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                pairs.append((str(item[0]), str(item[1])))
                pending_user = None
                continue
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = str(item.get("content", ""))
            if role == "user":
                pending_user = content
            elif role == "assistant" and pending_user is not None:
                pairs.append((pending_user, content))
                pending_user = None
        return pairs

    def _history_to_messages(self, history: Sequence[Tuple[str, str]] | None):
        return self._normalize_history_pairs(history)

    def _to_table_rows(self, results: List[dict]):
        rows = []
        for row in results:
            breakdown = row.get("score_breakdown", {})
            rows.append(
                {
                    "轮次": row["dialogue_id"],
                    "文本": row["text"],
                    "类别": row["category"],
                    "情绪类型": row.get("emotion_type", "中性"),
                    "情绪强度": row["emotion_score"],
                    "重要性": row["importance_score"],
                    "保留": row["should_keep"],
                    "类别权重": breakdown.get("category_weight", 0.0),
                    "轮次因子": breakdown.get("turn_factor", 0.0),
                    "长度因子": breakdown.get("length_factor", 0.0),
                    "情感因子": breakdown.get("sentiment_factor", 0.0),
                    "来源": row.get("emotion_source", "unknown"),
                }
            )
        return rows

    def _build_stats_text(self, stats: dict, saved_count: int = 0) -> str:
        return (
            "## 压缩统计\n\n"
            f"- 总对话数: {stats['total_count']}\n"
            f"- 保留条数: {stats['keep_count']}\n"
            f"- 丢弃条数: {stats['discard_count']}\n"
            f"- 原始字符数: {stats['original_tokens']}\n"
            f"- 保留字符数: {stats['kept_tokens']}\n"
            f"- 压缩率: {stats['compression_rate']}%\n"
            f"- 平均情绪强度: {stats['avg_emotion_score']}\n"
            f"- 平均重要性: {stats['avg_importance_score']}\n"
            f"- 实际写入记忆库: {saved_count}\n"
        )

    def _build_memory_text(self, results: List[dict]) -> str:
        kept = [row for row in results if row["should_keep"]]
        if not kept:
            return "## 保留记忆\n\n_本次没有达到保留阈值的内容。_"

        lines = ["## 保留记忆", ""]
        for item in kept:
            lines.append(f"**{item['dialogue_id']}.** {item['text']}")
            lines.append(
                f"_类别={item['category']} | 情绪={item.get('emotion_type', '中性')} | 重要性={item['importance_score']}_"
            )
            lines.append("")
        return "\n".join(lines)

    def _build_formula_text(self) -> str:
        return (
            "## 评分公式\n\n"
            "`I = w(c) * (1 + alpha * log2(1 + n)) * log(l) * max(e, beta)`\n\n"
            f"- alpha = {ALPHA}\n"
            f"- beta = {MIN_SENTIMENT_FACTOR}\n"
            f"- threshold = {IMPORTANCE_THRESHOLD}\n"
        )

    def _build_emotion_trend(self, results: List[dict]) -> str:
        if not results:
            return "## 情绪趋势\n\n_暂无数据。_"

        lines = ["## 情绪趋势", ""]
        for row in results:
            bars = "█" * max(1, int(round(row["emotion_score"] * 10)))
            lines.append(
                f"{row['dialogue_id']:>2}. {bars} {row['emotion_score']:.2f} ({row.get('emotion_type', '中性')})"
            )
        return "\n".join(lines)

    def process_dialogues(self, dialogue_text):
        if not (dialogue_text or "").strip():
            return None, "请输入对话文本。", "", "", ""

        dialogues = [line.strip() for line in dialogue_text.splitlines() if line.strip()]
        if not dialogues:
            return None, "请输入有效的多行对话。", "", "", ""

        results, stats = self.evaluator.evaluate_batch_multitask(dialogues)
        saved_count = self.manager.add_batch_memories(results)
        result_table = pd.DataFrame(self._to_table_rows(results))
        return (
            result_table,
            self._build_stats_text(stats, saved_count=saved_count),
            self._build_memory_text(results),
            self._build_emotion_trend(results),
            self._build_formula_text(),
        )

    def search_memory(self, query):
        if not (query or "").strip():
            return "请输入查询内容。"

        results = self.manager.retrieve_context(query, top_k=5)
        if not results:
            return "没有检索到相关记忆。"

        lines = [f"## 检索结果: {query}", ""]
        for idx, item in enumerate(results, 1):
            metadata = item["metadata"]
            lines.append(f"**{idx}.** {item['text']}")
            lines.append(
                f"_类别={metadata.get('category', '其他')} | 情绪={metadata.get('emotion_type', '中性')} | 分数={item.get('final_score', 0):.2f}_"
            )
            lines.append("")
        return "\n".join(lines)

    def view_all_memories(self):
        memories = self.manager.get_all_memories()
        if not memories:
            return "记忆库为空。"

        lines = [f"## 全部记忆 ({len(memories)} 条)", ""]
        for idx, memory in enumerate(memories, 1):
            metadata = memory["metadata"]
            lines.append(f"**{idx}.** {memory['text']}")
            lines.append(
                f"_类别={metadata.get('category', '其他')} | 情绪={metadata.get('emotion_type', '中性')} | 重要性={metadata.get('importance_score', 'N/A')}_"
            )
            lines.append("")
        return "\n".join(lines)

    def clear_memories(self):
        success = self.manager.clear_all_memories()
        return "已清空全部记忆。" if success else "清空失败。"

    def get_statistics(self):
        stats = self.manager.get_statistics()
        lines = [
            "## 系统统计",
            "",
            f"- 记忆总数: {stats['total_count']}",
            f"- 短期缓存: {stats.get('cache_size', 0)}",
            f"- SQLite 已启用: {stats.get('db_enabled', False)}",
            f"- 用户画像条数: {stats.get('profile_count', 0)}",
            "",
            "### 类别分布",
            "",
        ]
        if stats["category_distribution"]:
            for category, count in stats["category_distribution"].items():
                lines.append(f"- {category}: {count}")
        else:
            lines.append("- 无")
        lines.extend(["", "### 情绪分布", ""])
        if stats["emotion_distribution"]:
            for emotion, count in stats["emotion_distribution"].items():
                lines.append(f"- {emotion}: {count}")
        else:
            lines.append("- 无")
        return "\n".join(lines)

    def view_user_profile(self):
        profiles = self.manager.get_user_profile()
        if not profiles:
            return "暂无用户画像。"

        lines = ["## 用户画像", ""]
        for idx, item in enumerate(profiles, 1):
            lines.append(f"**{idx}.** `{item.get('key')}` = {item.get('value')}")
            lines.append(f"_置信度={item.get('confidence')} | 更新时间={item.get('updated_at')}_")
            lines.append("")
        return "\n".join(lines)

    def _persist_user_message(self, text: str):
        text = (text or "").strip()
        if not text:
            return
        result = self.evaluator.evaluate_single(text, dialogue_id=0)
        if result.get("should_keep"):
            self.manager.save_memory(
                text,
                {
                    "category": result.get("category", "其他"),
                    "importance_score": result.get("importance_score", 0.0),
                    "emotion_score": result.get("emotion_score", 0.0),
                    "emotion_type": result.get("emotion_type", "中性"),
                    "dialogue_id": 0,
                },
            )

    def _format_retrieved_memories(self, memories: List[dict]) -> str:
        if not memories:
            return "## 检索到的记忆\n\n_没有相关记忆。_"

        lines = ["## 检索到的记忆", ""]
        for idx, item in enumerate(memories, 1):
            metadata = item["metadata"]
            lines.append(f"**{idx}.** {item['text']}")
            lines.append(
                f"_类别={metadata.get('category', '其他')} | 分数={item.get('final_score', 0):.2f}_"
            )
            lines.append("")
        return "\n".join(lines)

    def _format_support(self, support: dict, source: str) -> str:
        return (
            "## Answer Support\n\n"
            f"- 输出来源: {source}\n"
            f"- 是否被记忆支撑: {support.get('supported', False)}\n"
            f"- 重合 token 数: {support.get('overlap_count', 0)}\n"
            f"- 重合 token: {', '.join(support.get('overlap_tokens', [])) or '无'}\n"
            f"- 建议动作: {support.get('action', 'accept')}\n"
        )

    def chat_with_agent(
        self,
        user_input,
        base_history,
        memory_history,
    ):
        user_input = (user_input or "").strip()
        if not user_input:
            return (
                self._history_to_messages(base_history),
                self._history_to_messages(memory_history),
                "请输入消息。",
                "## 检索到的记忆\n\n_暂无内容。_",
                "## Answer Support\n\n_暂无内容。_",
                "",
            )

        base_history = self._normalize_history_pairs(base_history)
        memory_history = self._normalize_history_pairs(memory_history)

        baseline = self.agent.answer_without_memory(user_input, base_history)
        with_memory = self.agent.answer_with_memory(user_input, memory_history, top_k=5)

        base_history.append((user_input, baseline["answer"]))
        memory_history.append((user_input, with_memory["answer"]))

        self._persist_user_message(user_input)

        diff_text = (
            "## 对比结果\n\n"
            f"- 无记忆 Agent: {baseline['answer']}\n"
            f"- 有记忆 Agent: {with_memory['answer']}\n"
        )
        return (
            self._history_to_messages(base_history),
            self._history_to_messages(memory_history),
            diff_text,
            self._format_retrieved_memories(with_memory.get("memories", [])),
            self._format_support(with_memory.get("support", {}), with_memory.get("source", "unknown")),
            "",
        )

    def _build_langgraph_metrics_markdown(self, turns: List[dict]) -> str:
        if not turns:
            return "## LangGraph 压缩统计\n\n_还没有对话。_"

        total_full = sum(turn["metrics"]["full_history_chars"] for turn in turns)
        total_window = sum(turn["metrics"]["window_chars"] for turn in turns)
        total_compressed = sum(turn["metrics"]["compressed_chars"] for turn in turns)
        total_saved_full = sum(turn["metrics"]["saved_vs_full"] for turn in turns)
        total_saved_window = sum(turn["metrics"]["saved_vs_window"] for turn in turns)
        kept_count = sum(1 for turn in turns if turn["turn_record"]["memory_saved"])
        api_count = sum(1 for turn in turns if turn["turn_record"]["source"] == "api")

        rate_full = round(total_saved_full / total_full * 100, 1) if total_full else 0.0
        rate_window = round(total_saved_window / total_window * 100, 1) if total_window else 0.0
        return (
            "## LangGraph 压缩统计\n\n"
            f"- 总轮次: {len(turns)}\n"
            f"- 写入长期记忆: {kept_count}\n"
            f"- API 轮次: {api_count}\n"
            f"- 全量历史字符: {total_full}\n"
            f"- 压缩上下文字符: {total_compressed}\n"
            f"- 相比全量历史节省: {total_saved_full} ({rate_full}%)\n"
            f"- 相比最近4轮窗口节省: {total_saved_window} ({rate_window}%)\n"
        )

    def _build_langgraph_turns_table(self, turns: List[dict]) -> pd.DataFrame:
        rows = []
        for idx, turn in enumerate(turns, 1):
            metrics = turn["metrics"]
            record = turn["turn_record"]
            rows.append(
                {
                    "轮次": idx,
                    "问题": record["query"],
                    "情绪": record["emotion_type"],
                    "类别": record["category"],
                    "重要性": record["importance_score"],
                    "已保留": record["memory_saved"],
                    "检索数": metrics["retrieved_count"],
                    "全量上下文": metrics["full_history_chars"],
                    "压缩上下文": metrics["compressed_chars"],
                    "节省vs全量": metrics["saved_vs_full"],
                    "节省vs窗口": metrics["saved_vs_window"],
                    "来源": record["source"],
                }
            )
        return pd.DataFrame(rows)

    def langgraph_chat(
        self,
        user_input,
        history,
        turn_state,
    ):
        user_input = (user_input or "").strip()
        if not user_input:
            empty_table = pd.DataFrame(columns=["轮次", "问题", "情绪", "类别", "重要性", "已保留", "检索数", "全量上下文", "压缩上下文", "节省vs全量", "节省vs窗口", "来源"])
            return (
                self._history_to_messages(history),
                "请输入消息。",
                "## 检索到的记忆\n\n_暂无内容。_",
                "## Answer Support\n\n_暂无内容。_",
                "## LangGraph 压缩统计\n\n_还没有对话。_",
                empty_table,
                history or [],
                turn_state or [],
                "",
            )

        history_pairs = self._normalize_history_pairs(history)
        turns = list(turn_state or [])
        result = self.langgraph_agent.chat(user_input, history_pairs, top_k=5)

        history_pairs.append((user_input, result["answer"]))
        turns.append(result)

        return (
            self._history_to_messages(history_pairs),
            result["answer"],
            self._format_retrieved_memories(result.get("memories", [])),
            self._format_support(result.get("support", {}), result.get("source", "unknown")),
            self._build_langgraph_metrics_markdown(turns),
            self._build_langgraph_turns_table(turns),
            history_pairs,
            turns,
            "",
        )


def create_demo():
    demo_app = MemorySystemDemo()

    with gr.Blocks(title="Memory Compression Agent Demo") as demo:
        gr.Markdown(
            """
# Memory Compression Agent Demo

这个界面保留原来的情感判断与记忆压缩流程，并新增一个基于 LangGraph 的聊天入口。
默认聊天模型已切换为 `minimax/minimax-m2.5:free`。情感判断链路仍然保留。
"""
        )

        with gr.Tabs():
            with gr.Tab("批量评估"):
                dialogue_input = gr.Textbox(
                    label="多行对话输入",
                    placeholder="每行一条对话，用于批量评估情绪与重要性。",
                    lines=12,
                )
                evaluate_btn = gr.Button("评估并压缩", variant="primary")
                result_table = gr.Dataframe(label="评估结果", wrap=True)
                with gr.Row():
                    stats_output = gr.Markdown(label="统计")
                    memory_output = gr.Markdown(label="保留记忆")
                emotion_trend_output = gr.Markdown(label="情绪趋势")
                formula_output = gr.Markdown(label="评分公式")
                evaluate_btn.click(
                    fn=demo_app.process_dialogues,
                    inputs=dialogue_input,
                    outputs=[result_table, stats_output, memory_output, emotion_trend_output, formula_output],
                    show_api=False,
                )

            with gr.Tab("Agent 对比"):
                gr.Markdown("左侧是不带记忆的回答，右侧是带记忆检索的回答。")
                with gr.Row():
                    base_chatbot = gr.Chatbot(label="无记忆 Agent", height=420)
                    memory_chatbot = gr.Chatbot(label="有记忆 Agent", height=420)
                user_message = gr.Textbox(label="输入消息", lines=3)
                send_btn = gr.Button("发送", variant="primary")
                clear_chat_btn = gr.Button("清空会话")
                diff_output = gr.Markdown(label="对比结果")
                with gr.Row():
                    retrieved_output = gr.Markdown(label="检索到的记忆")
                    support_output = gr.Markdown(label="Support")
                base_state = gr.State([])
                memory_state = gr.State([])
                send_btn.click(
                    fn=demo_app.chat_with_agent,
                    inputs=[user_message, base_state, memory_state],
                    outputs=[base_chatbot, memory_chatbot, diff_output, retrieved_output, support_output, user_message],
                    show_api=False,
                ).then(
                    fn=lambda base_hist, mem_hist: (base_hist, mem_hist),
                    inputs=[base_chatbot, memory_chatbot],
                    outputs=[base_state, memory_state],
                    show_api=False,
                )
                clear_chat_btn.click(
                    fn=lambda: ([], [], "## 对比结果\n\n_已清空。_", "## 检索到的记忆\n\n_暂无内容。_", "## Answer Support\n\n_暂无内容。_", [], []),
                    outputs=[base_chatbot, memory_chatbot, diff_output, retrieved_output, support_output, base_state, memory_state],
                    show_api=False,
                )

            with gr.Tab("LangGraph Agent"):
                gr.Markdown(
                    "每轮对话都会执行: 检索记忆 -> 生成回答 -> 情绪评估 -> 压缩摘要 -> 条件写入长期记忆 -> 统计上下文节省。"
                )
                langgraph_chatbot = gr.Chatbot(label="LangGraph Agent", height=460)
                langgraph_reply = gr.Markdown(label="本轮回答")
                langgraph_input = gr.Textbox(label="输入消息", lines=3)
                langgraph_send_btn = gr.Button("发送", variant="primary")
                langgraph_clear_btn = gr.Button("清空 LangGraph 会话")
                with gr.Row():
                    lg_retrieved_output = gr.Markdown(label="检索到的记忆")
                    lg_support_output = gr.Markdown(label="Support")
                lg_metrics_output = gr.Markdown(label="压缩统计")
                lg_turns_output = gr.Dataframe(label="逐轮压缩对比", wrap=True)
                lg_history_state = gr.State([])
                lg_turn_state = gr.State([])

                langgraph_send_btn.click(
                    fn=demo_app.langgraph_chat,
                    inputs=[langgraph_input, lg_history_state, lg_turn_state],
                    outputs=[
                        langgraph_chatbot,
                        langgraph_reply,
                        lg_retrieved_output,
                        lg_support_output,
                        lg_metrics_output,
                        lg_turns_output,
                        lg_history_state,
                        lg_turn_state,
                        langgraph_input,
                    ],
                    show_api=False,
                )
                langgraph_clear_btn.click(
                    fn=lambda: (
                        [],
                        "## 本轮回答\n\n_已清空。_",
                        "## 检索到的记忆\n\n_暂无内容。_",
                        "## Answer Support\n\n_暂无内容。_",
                        "## LangGraph 压缩统计\n\n_还没有对话。_",
                        pd.DataFrame(columns=["轮次", "问题", "情绪", "类别", "重要性", "已保留", "检索数", "全量上下文", "压缩上下文", "节省vs全量", "节省vs窗口", "来源"]),
                        [],
                        [],
                    ),
                    outputs=[
                        langgraph_chatbot,
                        langgraph_reply,
                        lg_retrieved_output,
                        lg_support_output,
                        lg_metrics_output,
                        lg_turns_output,
                        lg_history_state,
                        lg_turn_state,
                    ],
                    show_api=False,
                )

            with gr.Tab("记忆管理"):
                search_input = gr.Textbox(label="搜索记忆", placeholder="输入关键词")
                with gr.Row():
                    search_btn = gr.Button("检索")
                    view_all_btn = gr.Button("查看全部")
                    profile_btn = gr.Button("用户画像")
                    stats_btn = gr.Button("统计")
                    clear_btn = gr.Button("清空记忆")
                manage_output = gr.Markdown(label="输出")
                search_btn.click(fn=demo_app.search_memory, inputs=search_input, outputs=manage_output, show_api=False)
                view_all_btn.click(fn=demo_app.view_all_memories, outputs=manage_output, show_api=False)
                profile_btn.click(fn=demo_app.view_user_profile, outputs=manage_output, show_api=False)
                stats_btn.click(fn=demo_app.get_statistics, outputs=manage_output, show_api=False)
                clear_btn.click(fn=demo_app.clear_memories, outputs=manage_output, show_api=False)

    return demo


if __name__ == "__main__":
    demo = create_demo()
    print("系统已启动，请访问: http://127.0.0.1:7860")
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False, show_api=False)
