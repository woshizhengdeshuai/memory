"""项目配置"""
import os

# 四类场景与权重（与你的阶段设计对齐）
CATEGORY_WEIGHTS = {
    "敏感信息": 3.0,
    "业务指令": 2.0,
    "情感互动": 1.0,
    "无意义闲聊": 0.5,
    "其他": 0.8,
}

# 评分公式参数
ALPHA = 0.5
IMPORTANCE_THRESHOLD = 2.4
MIN_SENTIMENT_FACTOR = 0.2

# 短期记忆缓存层
SHORT_TERM_CACHE_SIZE = 12

# 数据库配置
SQLITE_DB_PATH = os.getenv("SQLITE_DB_PATH", "memory_system.db")

# API 配置（情感/分类可复用）
API_BASE_URL = os.getenv("API_BASE_URL", "https://openrouter.ai/api/v1")
API_KEY = os.getenv("API_KEY", "")
API_MODEL = os.getenv("API_MODEL", "arcee-ai/trinity-large-preview:free")
API_TIMEOUT = int(os.getenv("API_TIMEOUT", "20"))
