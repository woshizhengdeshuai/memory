"""
情感分析模块
优先使用模型 API，失败时自动回退到 SnowNLP，保证演示稳定性。
"""
import json
import os
from typing import Dict

import requests
try:
    from snownlp import SnowNLP
except Exception:  # pragma: no cover - runtime fallback
    SnowNLP = None


class SentimentAnalyzer:
    """情感分析器（API + 本地回退）"""

    def __init__(self):
        self.api_base_url = os.getenv(
            "SENTIMENT_API_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        ).rstrip("/")
        self.api_key = os.getenv("SENTIMENT_API_KEY", "").strip()
        self.api_model = os.getenv("SENTIMENT_API_MODEL", "qwen-plus")
        self.api_timeout = int(os.getenv("SENTIMENT_API_TIMEOUT", "20"))
        self.api_enabled = os.getenv("SENTIMENT_API_ENABLED", "1") == "1" and bool(self.api_key)
        self.allowed_emotion_types = {
            "喜悦",
            "悲伤",
            "愤怒",
            "焦虑",
            "压力",
            "恐惧",
            "平静",
            "中性",
        }

    def analyze(self, text: str) -> float:
        """兼容旧接口：仅返回情感强度分数（0-1）。"""
        return self.analyze_with_details(text)["emotion_score"]

    def analyze_with_details(self, text: str) -> Dict:
        """
        返回完整情感信息：
        - emotion_score: 0-1 情感强度
        - sentiment: positive/negative/neutral
        - emotion_type: 情感类型（由模型判断）
        - confidence: 0-1 置信度
        - source: api/local_fallback/local_only
        """
        if not text or not text.strip():
            return {
                "emotion_score": 0.0,
                "sentiment": "neutral",
                "emotion_type": "中性",
                "confidence": 0.0,
                "source": "empty_input",
            }

        if self.api_enabled:
            try:
                api_result = self._analyze_by_api(text)
                api_result["source"] = "api"
                return api_result
            except Exception as e:
                print(f"API 情感分析失败，回退本地模型: {e}")
                local_result = self._analyze_by_snownlp(text)
                local_result["source"] = "local_fallback"
                return local_result

        local_result = self._analyze_by_snownlp(text)
        local_result["source"] = "local_only"
        return local_result

    def _analyze_by_api(self, text: str) -> Dict:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.api_model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是情感分析器。只输出JSON，字段必须包含："
                        "sentiment(positive/negative/neutral), "
                        "emotion_type(只能从[喜悦,悲伤,愤怒,焦虑,压力,恐惧,平静,中性]中选择), "
                        "intensity(0-1), confidence(0-1)。"
                    ),
                },
                {"role": "user", "content": text},
            ],
        }

        resp = requests.post(
            f"{self.api_base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=self.api_timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        parsed = self._extract_json(content)

        sentiment = str(parsed.get("sentiment", "neutral")).lower().strip()
        if sentiment not in {"positive", "negative", "neutral"}:
            sentiment = "neutral"

        emotion_type = self._normalize_emotion_type(parsed.get("emotion_type", "中性"))
        intensity = self._clamp01(parsed.get("intensity", 0.5))
        confidence = self._clamp01(parsed.get("confidence", 0.7))
        return {
            "emotion_score": round(intensity, 2),
            "sentiment": sentiment,
            "emotion_type": emotion_type,
            "confidence": round(confidence, 2),
        }

    def _analyze_by_snownlp(self, text: str) -> Dict:
        if SnowNLP is None:
            # 没有本地情感包时，使用超轻量关键词规则兜底
            lowered = text.lower()
            positive_words = ["开心", "高兴", "幸福", "喜欢", "庆祝", "顺利"]
            negative_words = ["难过", "焦虑", "压力", "崩溃", "害怕", "生气", "失眠"]
            pos = sum(1 for w in positive_words if w in lowered)
            neg = sum(1 for w in negative_words if w in lowered)
            if pos == neg == 0:
                sentiment = "neutral"
                emotion_intensity = 0.3
            elif pos >= neg:
                sentiment = "positive"
                emotion_intensity = 0.6
            else:
                sentiment = "negative"
                emotion_intensity = 0.7
            return {
                "emotion_score": round(emotion_intensity, 2),
                "sentiment": sentiment,
                "emotion_type": self._infer_emotion_type_by_rules(text, sentiment),
                "confidence": 0.45,
            }

        s = SnowNLP(text)
        sentiment_score = float(s.sentiments)  # 越接近1越正向
        emotion_intensity = abs(sentiment_score - 0.5) * 2

        if sentiment_score > 0.6:
            sentiment = "positive"
        elif sentiment_score < 0.4:
            sentiment = "negative"
        else:
            sentiment = "neutral"

        return {
            "emotion_score": round(emotion_intensity, 2),
            "sentiment": sentiment,
            "emotion_type": self._infer_emotion_type_by_rules(text, sentiment),
            "confidence": 0.6,
        }

    def _extract_json(self, content: str) -> Dict:
        content = content.strip()
        try:
            return json.loads(content)
        except Exception:
            start = content.find("{")
            end = content.rfind("}")
            if start >= 0 and end > start:
                return json.loads(content[start : end + 1])
            raise ValueError(f"无法解析 JSON: {content}")

    def _clamp01(self, v) -> float:
        try:
            value = float(v)
        except Exception:
            value = 0.5
        return max(0.0, min(1.0, value))

    def _normalize_emotion_type(self, value) -> str:
        raw = str(value).strip()
        mapping = {
            "开心": "喜悦",
            "高兴": "喜悦",
            "快乐": "喜悦",
            "难过": "悲伤",
            "伤心": "悲伤",
            "生气": "愤怒",
            "紧张": "焦虑",
            "担忧": "焦虑",
            "害怕": "恐惧",
            "neutral": "中性",
            "calm": "平静",
            "anxiety": "焦虑",
            "fear": "恐惧",
            "anger": "愤怒",
            "sadness": "悲伤",
            "joy": "喜悦",
            "stress": "压力",
        }
        normalized = mapping.get(raw, raw)
        if normalized not in self.allowed_emotion_types:
            return "中性"
        return normalized

    def _infer_emotion_type_by_rules(self, text: str, sentiment: str) -> str:
        rule_map = {
            "焦虑": ["焦虑", "紧张", "不安", "慌"],
            "压力": ["压力", "ddl", "截止", "赶", "任务重"],
            "悲伤": ["难过", "伤心", "孤独", "无助", "失落"],
            "愤怒": ["生气", "愤怒", "烦", "气死", "吵架"],
            "恐惧": ["害怕", "恐惧", "担心", "怕", "恐慌"],
            "喜悦": ["开心", "高兴", "快乐", "幸福", "庆祝"],
            "平静": ["平静", "放松", "轻松", "稳定", "安心"],
        }
        for emotion_type, keywords in rule_map.items():
            for keyword in keywords:
                if keyword in text:
                    return emotion_type
        if sentiment == "positive":
            return "喜悦"
        if sentiment == "negative":
            return "压力"
        return "中性"

    def get_emotion_label(self, score: float) -> str:
        """将强度分映射到标签。"""
        if score < 0.3:
            return "平淡"
        if score < 0.6:
            return "一般"
        if score < 0.8:
            return "较强"
        return "强烈"
