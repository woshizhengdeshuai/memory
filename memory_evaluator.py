"""
Memory value evaluator.
Implements multi-factor scoring and keep/discard decisions.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
from typing import Callable, Dict, List, Optional, Tuple

from category_classifier import CategoryClassifier
from sentiment_analyzer import SentimentAnalyzer
from config import ALPHA, IMPORTANCE_THRESHOLD, MIN_SENTIMENT_FACTOR


class MemoryEvaluator:
    """Memory value evaluator."""

    def __init__(self):
        self.classifier = CategoryClassifier()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.conversation_topics = {}  # Track topic persistence by category.

    def evaluate_single(self, text: str, dialogue_id: int) -> Dict:
        """Evaluate a single dialogue record."""
        category = self.classifier.classify(text)
        category_weight = self.classifier.get_weight(category)
        emotion_details = self.sentiment_analyzer.analyze_with_details(text)
        text_length = len(text)

        if category not in self.conversation_topics:
            self.conversation_topics[category] = 1
        else:
            self.conversation_topics[category] += 1
        turn_count = self.conversation_topics[category]

        return self._build_result(
            dialogue_id=dialogue_id,
            text=text,
            category=category,
            category_weight=category_weight,
            text_length=text_length,
            turn_count=turn_count,
            emotion_details=emotion_details,
        )

    def _build_result(
        self,
        dialogue_id: int,
        text: str,
        category: str,
        category_weight: float,
        text_length: int,
        turn_count: int,
        emotion_details: Dict,
    ) -> Dict:
        emotion_score = emotion_details.get("emotion_score", 0.0)
        score_breakdown = self._calculate_importance_breakdown(
            category_weight=category_weight,
            turn_count=turn_count,
            text_length=text_length,
            emotion_score=emotion_score,
        )
        importance_score = score_breakdown["importance_score"]
        should_keep = importance_score >= IMPORTANCE_THRESHOLD

        emotion_label = self.sentiment_analyzer.get_emotion_label(emotion_score)
        source = emotion_details.get("source", "unknown")
        emotion_type = emotion_details.get("emotion_type", "中性")

        return {
            "dialogue_id": dialogue_id,
            "text": text,
            "category": category,
            "category_weight": category_weight,
            "emotion_score": emotion_score,
            "emotion_label": emotion_label,
            "emotion_confidence": emotion_details.get("confidence", 0.0),
            "emotion_source": source,
            "sentiment_polarity": emotion_details.get("sentiment", "neutral"),
            "emotion_type": emotion_type,
            "text_length": text_length,
            "turn_count": turn_count,
            "importance_score": round(importance_score, 2),
            "score_breakdown": score_breakdown,
            "formula_text": self.get_formula_text(),
            "decision": "保留" if should_keep else "丢弃",
            "should_keep": should_keep,
            "decision_reason": self._build_decision_reason(
                category=category,
                score=importance_score,
                emotion_label=emotion_label,
                emotion_type=emotion_type,
                should_keep=should_keep,
                source=source,
                score_breakdown=score_breakdown,
            ),
        }

    def _calculate_importance(
        self,
        category_weight: float,
        turn_count: int,
        text_length: int,
        emotion_score: float,
    ) -> float:
        return self._calculate_importance_breakdown(
            category_weight=category_weight,
            turn_count=turn_count,
            text_length=text_length,
            emotion_score=emotion_score,
        )["importance_score"]

    def _calculate_importance_breakdown(
        self,
        category_weight: float,
        turn_count: int,
        text_length: int,
        emotion_score: float,
    ) -> Dict:
        """
        Formula:
        Score = W * (1 + alpha * log2(1+N)) * log(L) * S
        """
        turn_factor = 1 + ALPHA * math.log2(1 + turn_count)
        length_factor = math.log(max(text_length, 2))
        sentiment_factor = max(emotion_score, MIN_SENTIMENT_FACTOR)
        importance_score = category_weight * turn_factor * length_factor * sentiment_factor
        return {
            "category_weight": round(category_weight, 4),
            "turn_factor": round(turn_factor, 4),
            "length_factor": round(length_factor, 4),
            "sentiment_factor": round(sentiment_factor, 4),
            "raw_emotion_score": round(emotion_score, 4),
            "alpha": ALPHA,
            "min_sentiment_factor": MIN_SENTIMENT_FACTOR,
            "threshold": IMPORTANCE_THRESHOLD,
            "importance_score": round(importance_score, 4),
        }

    def get_formula_text(self) -> str:
        return (
            "I = w(c) * (1 + alpha * log2(1 + n)) * log(l) * max(e, beta), "
            f"alpha={ALPHA}, beta={MIN_SENTIMENT_FACTOR}, threshold={IMPORTANCE_THRESHOLD}"
        )

    def _build_stats(self, results: List[Dict]) -> Dict:
        total_count = len(results)
        keep_count = sum(1 for r in results if r["should_keep"])
        discard_count = total_count - keep_count

        original_tokens = sum(r["text_length"] for r in results)
        kept_tokens = sum(r["text_length"] for r in results if r["should_keep"])
        compression_rate = (1 - kept_tokens / original_tokens) * 100 if original_tokens > 0 else 0
        avg_importance = (
            sum(r["importance_score"] for r in results) / total_count if total_count > 0 else 0.0
        )

        return {
            "total_count": total_count,
            "keep_count": keep_count,
            "discard_count": discard_count,
            "keep_rate": round(keep_count / total_count * 100, 1) if total_count > 0 else 0,
            "original_tokens": original_tokens,
            "kept_tokens": kept_tokens,
            "compression_rate": round(compression_rate, 1),
            "avg_emotion_score": round(
                sum(r["emotion_score"] for r in results) / total_count, 2
            )
            if total_count > 0
            else 0.0,
            "avg_importance_score": round(avg_importance, 2),
            "formula_text": self.get_formula_text(),
        }

    def evaluate_batch(self, dialogues: List[str]) -> Tuple[List[Dict], Dict]:
        """Sequential batch evaluation."""
        self.conversation_topics.clear()

        results = []
        for idx, text in enumerate(dialogues, 1):
            results.append(self.evaluate_single(text, idx))

        return results, self._build_stats(results)

    def evaluate_batch_multitask(
        self,
        dialogues: List[str],
        max_workers: int = 6,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[List[Dict], Dict]:
        """Multi-task batch evaluation with concurrent sentiment analysis."""
        self.conversation_topics.clear()
        if not dialogues:
            return [], self._build_stats([])

        categories = [self.classifier.classify(text) for text in dialogues]
        category_weights = [self.classifier.get_weight(c) for c in categories]
        emotions: List[Optional[Dict]] = [None] * len(dialogues)

        worker_count = max(1, min(max_workers, len(dialogues)))
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            futures = {
                pool.submit(self.sentiment_analyzer.analyze_with_details, text): idx
                for idx, text in enumerate(dialogues)
            }
            completed = 0
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    emotions[idx] = future.result()
                except Exception:
                    emotions[idx] = {
                        "emotion_score": 0.0,
                        "sentiment": "neutral",
                        "emotion_type": "中性",
                        "confidence": 0.0,
                        "source": "parallel_error",
                    }
                completed += 1
                if progress_callback:
                    progress_callback(completed, len(dialogues))

        results: List[Dict] = []
        for idx, text in enumerate(dialogues, 1):
            category = categories[idx - 1]
            if category not in self.conversation_topics:
                self.conversation_topics[category] = 1
            else:
                self.conversation_topics[category] += 1
            turn_count = self.conversation_topics[category]

            emotion_details = emotions[idx - 1] or {
                "emotion_score": 0.0,
                "sentiment": "neutral",
                "emotion_type": "中性",
                "confidence": 0.0,
                "source": "parallel_missing",
            }
            results.append(
                self._build_result(
                    dialogue_id=idx,
                    text=text,
                    category=category,
                    category_weight=category_weights[idx - 1],
                    text_length=len(text),
                    turn_count=turn_count,
                    emotion_details=emotion_details,
                )
            )

        return results, self._build_stats(results)

    def _build_decision_reason(
        self,
        category: str,
        score: float,
        emotion_label: str,
        emotion_type: str,
        should_keep: bool,
        source: str,
        score_breakdown: Dict,
    ) -> str:
        threshold_cmp = "高于" if should_keep else "低于"
        return (
            f"类别={category}，情感类型={emotion_type}，情感强度={emotion_label}，情感来源={source}；"
            f"W={score_breakdown['category_weight']}, T={score_breakdown['turn_factor']}, "
            f"L={score_breakdown['length_factor']}, S={score_breakdown['sentiment_factor']}；"
            f"重要指数 {score:.2f} {threshold_cmp} 阈值 {IMPORTANCE_THRESHOLD:.2f}"
        )

    def reset(self):
        self.conversation_topics.clear()
