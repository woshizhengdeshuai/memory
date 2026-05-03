"""LangGraph-based conversational agent with memory compression metrics."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple, TypedDict

from llm_client import LLMClient
from memory_evaluator import MemoryEvaluator
from memory_manager import MemoryManager
from rag_pipeline import SelfRAGPipeline

try:
    from langgraph.graph import END, StateGraph
except Exception:  # pragma: no cover - optional dependency at runtime
    END = None
    StateGraph = None


class AgentState(TypedDict, total=False):
    query: str
    history: List[Tuple[str, str]]
    top_k: int
    memories: List[Dict]
    answer: str
    source: str
    support: Dict
    turn_record: Dict
    metrics: Dict


class LangGraphAgentService:
    def __init__(self, memory_manager: MemoryManager, evaluator: MemoryEvaluator):
        self.memory_manager = memory_manager
        self.evaluator = evaluator
        self.rag = SelfRAGPipeline(memory_manager)
        self.llm = LLMClient()
        self.graph = self._build_graph()

    def chat(
        self,
        query: str,
        history: Sequence[Tuple[str, str]] | None,
        top_k: int = 5,
    ) -> Dict:
        state: AgentState = {
            "query": query,
            "history": list(history or []),
            "top_k": top_k,
        }
        if self.graph is not None:
            result = self.graph.invoke(state)
        else:
            result = self._run_without_langgraph(state)
        return dict(result)

    def _build_graph(self):
        if StateGraph is None:
            return None

        graph = StateGraph(AgentState)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("respond", self._respond_node)
        graph.add_node("compress", self._compress_node)
        graph.add_node("measure", self._measure_node)
        graph.set_entry_point("retrieve")
        graph.add_edge("retrieve", "respond")
        graph.add_edge("respond", "compress")
        graph.add_edge("compress", "measure")
        graph.add_edge("measure", END)
        return graph.compile()

    def _run_without_langgraph(self, state: AgentState) -> AgentState:
        state = self._retrieve_node(state)
        state = self._respond_node(state)
        state = self._compress_node(state)
        state = self._measure_node(state)
        return state

    def _retrieve_node(self, state: AgentState) -> AgentState:
        memories = self.rag.retrieve_context(query=state["query"], top_k=state.get("top_k", 5))
        state["memories"] = memories
        return state

    def _respond_node(self, state: AgentState) -> AgentState:
        memories = state.get("memories", [])
        query = state["query"]
        history = state.get("history", [])

        answer = self._answer_with_memories(query, history, memories)
        support = self.rag.self_check(answer, memories, min_overlap=1) if memories else {
            "supported": False,
            "overlap_count": 0,
            "overlap_tokens": [],
            "action": "no_memory",
        }
        state["answer"] = answer
        state["source"] = "api" if self.llm.available else "fallback"
        state["support"] = support
        return state

    def _compress_node(self, state: AgentState) -> AgentState:
        query = state["query"]
        answer = state["answer"]
        memories = state.get("memories", [])
        history = state.get("history", [])

        emotion_result = self.evaluator.evaluate_single(query, dialogue_id=len(history) + 1)
        summary_text = self._summarize_turn(query, answer, emotion_result, memories)

        saved = False
        if emotion_result.get("should_keep"):
            saved = self.memory_manager.save_memory(
                summary_text,
                {
                    "category": emotion_result.get("category", "其他"),
                    "importance_score": emotion_result.get("importance_score", 0.0),
                    "emotion_score": emotion_result.get("emotion_score", 0.0),
                    "emotion_type": emotion_result.get("emotion_type", "中性"),
                    "dialogue_id": len(history) + 1,
                },
            )

        state["turn_record"] = {
            "query": query,
            "answer": answer,
            "summary": summary_text,
            "memory_saved": saved,
            "importance_score": emotion_result.get("importance_score", 0.0),
            "emotion_type": emotion_result.get("emotion_type", "中性"),
            "emotion_score": emotion_result.get("emotion_score", 0.0),
            "category": emotion_result.get("category", "其他"),
            "source": state.get("source", "fallback"),
        }
        return state

    def _measure_node(self, state: AgentState) -> AgentState:
        history = state.get("history", [])
        memories = state.get("memories", [])
        summary = state.get("turn_record", {}).get("summary", "")
        query = state["query"]

        full_history_chars = sum(len(user) + len(assistant) for user, assistant in history) + len(query)
        recent_window = list(history)[-4:]
        window_chars = sum(len(user) + len(assistant) for user, assistant in recent_window) + len(query)
        memory_chars = sum(len(item.get("text", "")) for item in memories)
        compressed_chars = memory_chars + len(summary)

        saved_vs_full = max(full_history_chars - compressed_chars, 0)
        saved_vs_window = max(window_chars - compressed_chars, 0)
        state["metrics"] = {
            "full_history_chars": full_history_chars,
            "window_chars": window_chars,
            "memory_chars": memory_chars,
            "compressed_chars": compressed_chars,
            "saved_vs_full": saved_vs_full,
            "saved_vs_window": saved_vs_window,
            "compression_rate_vs_full": round(saved_vs_full / full_history_chars * 100, 1) if full_history_chars else 0.0,
            "compression_rate_vs_window": round(saved_vs_window / window_chars * 100, 1) if window_chars else 0.0,
            "retrieved_count": len(memories),
        }
        return state

    def _answer_with_memories(
        self,
        query: str,
        history: Sequence[Tuple[str, str]],
        memories: List[Dict],
    ) -> str:
        if self.llm.available:
            messages = [
                {
                    "role": "system",
                    "content": (
                        "你是用 LangGraph 组织流程的中文记忆助理。"
                        "如果历史记忆足够支撑答案，就直接回答；如果不足，明确说明不足。"
                        "回答保持简洁、具体。"
                    ),
                }
            ]
            if memories:
                memory_block = "\n".join(f"- {item['text']}" for item in memories)
                messages.append(
                    {
                        "role": "system",
                        "content": f"可用压缩记忆如下：\n{memory_block}",
                    }
                )
            for user_text, assistant_text in list(history)[-4:]:
                messages.append({"role": "user", "content": user_text})
                if assistant_text:
                    messages.append({"role": "assistant", "content": assistant_text})
            messages.append({"role": "user", "content": query})
            return self.llm.chat(messages, temperature=0.2)

        if memories:
            joined = "；".join(item.get("text", "") for item in memories[:3] if item.get("text"))
            return f"基于当前检索到的记忆，我建议优先参考：{joined}"
        return f"当前没有检索到相关记忆，我先直接回答你的问题：{query}"

    def _summarize_turn(
        self,
        query: str,
        answer: str,
        emotion_result: Dict,
        memories: List[Dict],
    ) -> str:
        if self.llm.available:
            try:
                memory_hint = "\n".join(f"- {item['text']}" for item in memories[:3]) if memories else "无"
                messages = [
                    {
                        "role": "system",
                        "content": (
                            "请把一次对话压缩成一条长期记忆。"
                            "保留稳定事实、用户偏好、约束、任务、关键情绪。"
                            "输出纯文本，不超过120字。"
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"用户消息：{query}\n"
                            f"助手回复：{answer}\n"
                            f"情绪类型：{emotion_result.get('emotion_type', '中性')}\n"
                            f"候选记忆：{memory_hint}"
                        ),
                    },
                ]
                return self.llm.chat(messages, temperature=0.1)
            except Exception:
                pass

        emotion_type = emotion_result.get("emotion_type", "中性")
        category = emotion_result.get("category", "其他")
        answer_brief = answer[:60].replace("\n", " ")
        return f"用户提到：{query[:40]}；情绪={emotion_type}；类别={category}；回复摘要：{answer_brief}"
