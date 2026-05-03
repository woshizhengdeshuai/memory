"""Baseline and memory-augmented agent responses."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from llm_client import LLMClient
from memory_manager import MemoryManager
from rag_pipeline import SelfRAGPipeline


class AgentService:
    """Generate baseline and memory-augmented answers for side-by-side comparison."""

    def __init__(self, memory_manager: MemoryManager):
        self.memory_manager = memory_manager
        self.rag = SelfRAGPipeline(memory_manager)
        self.llm = LLMClient()

    def answer_without_memory(
        self,
        query: str,
        history: Sequence[Tuple[str, str]],
    ) -> Dict:
        system_prompt = (
            "你是一个简洁、可靠的中文助理。"
            "回答时优先直接解决用户问题，不要虚构记忆，不要输出无关解释。"
        )
        answer, source = self._generate_answer(
            system_prompt=system_prompt,
            query=query,
            history=history,
            memories=[],
        )
        return {"answer": answer, "source": source}

    def answer_with_memory(
        self,
        query: str,
        history: Sequence[Tuple[str, str]],
        top_k: int = 5,
    ) -> Dict:
        memories = self.rag.retrieve_context(query=query, top_k=top_k)
        system_prompt = (
            "你是一个带记忆检索能力的中文助理。"
            "如果检索到的记忆与当前问题相关，请优先利用这些记忆回答；"
            "如果不相关，不要强行引用。"
        )
        answer, source = self._generate_answer(
            system_prompt=system_prompt,
            query=query,
            history=history,
            memories=memories,
        )
        support = self.rag.self_check(answer, memories, min_overlap=1) if memories else {
            "supported": False,
            "overlap_count": 0,
            "overlap_tokens": [],
            "action": "no_memory",
        }
        return {
            "answer": answer,
            "source": source,
            "memories": memories,
            "support": support,
        }

    def _generate_answer(
        self,
        system_prompt: str,
        query: str,
        history: Sequence[Tuple[str, str]],
        memories: List[Dict],
    ) -> Tuple[str, str]:
        if self.llm.available:
            try:
                return self._generate_answer_by_api(system_prompt, query, history, memories), "api"
            except Exception:
                pass
        return self._generate_answer_by_rules(query, memories), "fallback"

    def _generate_answer_by_api(
        self,
        system_prompt: str,
        query: str,
        history: Sequence[Tuple[str, str]],
        memories: List[Dict],
    ) -> str:
        messages = [{"role": "system", "content": system_prompt}]
        if memories:
            memory_block = "\n".join(f"- {item['text']}" for item in memories)
            messages.append(
                {
                    "role": "system",
                    "content": f"以下是与你当前回答相关的历史记忆，请按需使用：\n{memory_block}",
                }
            )
        for user_text, assistant_text in list(history)[-4:]:
            messages.append({"role": "user", "content": user_text})
            if assistant_text:
                messages.append({"role": "assistant", "content": assistant_text})
        messages.append({"role": "user", "content": query})
        return self.llm.chat(messages, temperature=0.2)

    def _generate_answer_by_rules(self, query: str, memories: List[Dict]) -> str:
        if not memories:
            return f"当前没有可用记忆，我先基于你的这句话直接回应：{query}"

        facts: List[str] = []
        for item in memories[:3]:
            text = item.get("text", "").strip()
            if text and text not in facts:
                facts.append(text)
        fact_block = "；".join(facts)
        return f"结合检索到的历史信息，我建议优先参考这些内容：{fact_block}"
