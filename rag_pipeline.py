"""轻量 RAG + Self-RAG 闭环模块"""
from typing import Dict, List

from memory_manager import MemoryManager


class SelfRAGPipeline:
    def __init__(self, memory_manager: MemoryManager):
        self.memory_manager = memory_manager

    def retrieve_context(self, query: str, top_k: int = 5) -> List[Dict]:
        return self.memory_manager.retrieve_context(query=query, top_k=top_k)

    def build_prompt(self, system_prompt: str, query: str, memories: List[Dict]) -> str:
        memory_block = "\n".join([f"- {m['text']}" for m in memories]) if memories else "- 无"
        return (
            f"{system_prompt}\n\n"
            f"[Retrieved_Memories]\n{memory_block}\n\n"
            f"[Current_Query]\n{query}\n"
        )

    def self_check(self, answer: str, memories: List[Dict], min_overlap: int = 1) -> Dict:
        """简单反思：检查回答与检索记忆是否存在关键词重合。"""
        answer_tokens = set(self._cut(answer))
        support_tokens = set()
        for m in memories:
            support_tokens.update(self._cut(m.get("text", "")))

        overlap = answer_tokens & support_tokens
        supported = len(overlap) >= min_overlap

        return {
            "supported": supported,
            "overlap_count": len(overlap),
            "overlap_tokens": sorted(list(overlap))[:20],
            "action": "accept" if supported else "re_retrieve",
        }

    def _cut(self, text: str) -> List[str]:
        cleaned = text.replace("，", " ").replace("。", " ").replace("、", " ")
        tokens = [x.strip() for x in cleaned.split() if x.strip()]
        if tokens:
            return tokens
        # 无空格文本降级为字级切分
        return [c for c in text if c.strip()]
