"""对话场景分类器（关键词规则，后续可替换为 zero-shot/API）"""
from typing import Dict, List

from config import CATEGORY_WEIGHTS


class CategoryClassifier:
    """将对话映射到四类记忆场景。"""

    def __init__(self):
        self.keywords: Dict[str, List[str]] = {
            "敏感信息": [
                "过敏", "病", "疼", "医院", "医生", "药", "隐私", "身份证", "手机号", "邮箱", "地址", "银行卡", "密码",
                "抑郁", "焦虑", "失眠", "心理", "复查", "诊断",
            ],
            "业务指令": [
                "帮我", "请", "需要", "必须", "任务", "项目", "deadline", "截止", "提交", "提醒", "安排", "执行",
                "论文", "汇报", "会议", "计划", "TODO", "明天", "下周", "立刻",
            ],
            "情感互动": [
                "难过", "孤独", "开心", "高兴", "生气", "烦", "焦虑", "害怕", "无助", "幸福", "崩溃", "压力",
                "喜欢", "讨厌", "想念", "失望", "委屈", "感动",
            ],
            "无意义闲聊": [
                "哈哈", "嗯", "哦", "天气", "吃了吗", "随便", "聊聊", "电影", "音乐", "游戏", "八卦", "在吗",
            ],
        }

    def classify(self, text: str) -> str:
        scores = {k: 0 for k in self.keywords.keys()}
        lowered = text.lower()

        for category, words in self.keywords.items():
            for w in words:
                if w.lower() in lowered:
                    scores[category] += 1

        best_category = max(scores, key=scores.get)
        if scores[best_category] == 0:
            return "其他"
        return best_category

    def get_weight(self, category: str) -> float:
        return CATEGORY_WEIGHTS.get(category, CATEGORY_WEIGHTS["其他"])

    def get_all_categories(self) -> List[str]:
        return list(CATEGORY_WEIGHTS.keys())
