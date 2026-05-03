"""记忆管理模块：短期缓存 + SQLite 持久层（用户画像 + 长期记忆）"""
import json
import math
import re
import sqlite3
from collections import deque
from datetime import datetime
from typing import Dict, List, Optional

from config import SHORT_TERM_CACHE_SIZE, SQLITE_DB_PATH


class MemoryManager:
    """长期记忆管理器（数据库版）。"""

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or SQLITE_DB_PATH
        self.short_term_cache = deque(maxlen=SHORT_TERM_CACHE_SIZE)
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    category TEXT,
                    importance_score REAL,
                    emotion_score REAL,
                    emotion_type TEXT,
                    dialogue_id INTEGER,
                    intent TEXT,
                    entities_json TEXT,
                    summary TEXT,
                    triples_json TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_profiles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT NOT NULL UNIQUE,
                    value TEXT NOT NULL,
                    source_memory_id INTEGER,
                    confidence REAL DEFAULT 0.7,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(source_memory_id) REFERENCES memories(id)
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories(created_at)")

    def add_to_cache(self, text: str, metadata: Optional[Dict] = None):
        self.short_term_cache.append(
            {
                "text": text,
                "metadata": metadata or {},
                "timestamp": datetime.now().isoformat(),
            }
        )

    def _infer_intent(self, text: str) -> str:
        rules = {
            "求助": ["帮我", "怎么", "请", "建议", "需要"],
            "告知": ["我", "已经", "目前", "现在", "刚刚"],
            "计划": ["明天", "下周", "打算", "计划", "准备"],
            "提醒": ["记得", "提醒", "不要忘"],
        }
        for intent, keywords in rules.items():
            if any(k in text for k in keywords):
                return intent
        return "闲聊"

    def _extract_entities(self, text: str) -> List[str]:
        entities = []
        entities.extend(re.findall(r"1\d{10}", text))
        entities.extend(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text))
        entities.extend(re.findall(r"\d{1,2}月\d{1,2}日|\d{4}-\d{2}-\d{2}|明天|下周", text))

        for keyword in ["花生过敏", "过敏", "论文", "答辩", "复查", "项目", "面试", "医院", "deadline"]:
            if keyword in text:
                entities.append(keyword)

        seen = set()
        uniq = []
        for e in entities:
            if e not in seen:
                seen.add(e)
                uniq.append(e)
        return uniq

    def _extract_triples(self, text: str, metadata: Dict, entities: List[str]) -> List[Dict]:
        triples = [{"subject": "用户", "predicate": "表达情感", "object": metadata.get("emotion_type", "中性")}]
        if metadata.get("category"):
            triples.append({"subject": "对话", "predicate": "类别", "object": metadata["category"]})
        for ent in entities[:6]:
            triples.append({"subject": "用户", "predicate": "提及", "object": ent})
        if "过敏" in text:
            triples.append({"subject": "用户", "predicate": "健康约束", "object": "过敏"})
        return triples

    def _to_structured(self, text: str, metadata: Dict) -> Dict:
        entities = self._extract_entities(text)
        return {
            "intent": self._infer_intent(text),
            "entities": entities,
            "summary": text[:120],
            "triples": self._extract_triples(text, metadata, entities),
        }

    def _upsert_profile(self, conn: sqlite3.Connection, key: str, value: str, source_memory_id: int, confidence: float = 0.75):
        now = datetime.now().isoformat()
        conn.execute(
            """
            INSERT INTO user_profiles(key, value, source_memory_id, confidence, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
              value=excluded.value,
              source_memory_id=excluded.source_memory_id,
              confidence=excluded.confidence,
              updated_at=excluded.updated_at
            """,
            (key, value, source_memory_id, confidence, now),
        )

    def _extract_profile_facts(self, text: str, metadata: Dict, structured: Dict) -> Dict[str, str]:
        facts = {}

        email = re.search(r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})", text)
        phone = re.search(r"(1\d{10})", text)
        if email:
            facts["contact_email"] = email.group(1)
        if phone:
            facts["contact_phone"] = phone.group(1)

        if "过敏" in text:
            facts["health_allergy"] = "存在过敏风险"
        if "论文" in text:
            facts["current_task"] = "论文相关任务"
        if "答辩" in text:
            facts["milestone"] = "准备答辩"

        emotion_type = metadata.get("emotion_type")
        if emotion_type:
            facts["recent_emotion_type"] = str(emotion_type)

        entities = structured.get("entities", [])
        if entities:
            facts["recent_entities"] = ",".join(entities[:5])

        return facts

    def save_memory(self, text: str, metadata: Dict) -> bool:
        try:
            enriched_meta = dict(metadata)
            enriched_meta.setdefault("timestamp", datetime.now().isoformat())
            structured = self._to_structured(text, enriched_meta)

            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO memories(
                        text, category, importance_score, emotion_score, emotion_type,
                        dialogue_id, intent, entities_json, summary, triples_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        text,
                        enriched_meta.get("category", "其他"),
                        float(enriched_meta.get("importance_score", 0.0)),
                        float(enriched_meta.get("emotion_score", 0.0)),
                        enriched_meta.get("emotion_type", "中性"),
                        int(enriched_meta.get("dialogue_id", 0)),
                        structured["intent"],
                        json.dumps(structured["entities"], ensure_ascii=False),
                        structured["summary"],
                        json.dumps(structured["triples"], ensure_ascii=False),
                        enriched_meta.get("timestamp"),
                    ),
                )
                memory_id = cur.lastrowid

                facts = self._extract_profile_facts(text, enriched_meta, structured)
                for k, v in facts.items():
                    self._upsert_profile(conn, k, v, source_memory_id=memory_id)

            return True
        except Exception as e:
            print(f"保存记忆失败: {e}")
            return False

    def add_batch_memories(self, results: List[Dict]):
        kept = [r for r in results if r.get("should_keep")]
        saved = 0
        for memory in kept:
            ok = self.save_memory(
                memory["text"],
                {
                    "category": memory.get("category", "其他"),
                    "importance_score": memory.get("importance_score", 0.0),
                    "emotion_score": memory.get("emotion_score", 0.0),
                    "emotion_type": memory.get("emotion_type", "中性"),
                    "dialogue_id": memory.get("dialogue_id", 0),
                    "timestamp": datetime.now().isoformat(),
                },
            )
            if ok:
                saved += 1
        return saved

    def _time_decay(self, timestamp: str, half_life_days: float = 30.0) -> float:
        try:
            dt = datetime.fromisoformat(timestamp)
            age_days = (datetime.now() - dt).total_seconds() / 86400.0
            return math.exp(-math.log(2) * max(age_days, 0.0) / half_life_days)
        except Exception:
            return 1.0

    def retrieve_context(self, query: str, top_k: int = 5, category: Optional[str] = None) -> List[Dict]:
        if not query.strip():
            return []

        sql = "SELECT * FROM memories WHERE (text LIKE ? OR summary LIKE ?)"
        params: List[object] = [f"%{query}%", f"%{query}%"]
        if category:
            sql += " AND category = ?"
            params.append(category)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(top_k * 6, top_k))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            if not rows:
                fallback_sql = "SELECT * FROM memories"
                fallback_params: List[object] = []
                if category:
                    fallback_sql += " WHERE category = ?"
                    fallback_params.append(category)
                fallback_sql += " ORDER BY id DESC LIMIT ?"
                fallback_params.append(max(top_k * 10, top_k))
                rows = conn.execute(fallback_sql, fallback_params).fetchall()

        results = []
        query_tokens = set(self._expand_query_tokens(query))
        for row in rows:
            text = row["text"]
            summary = row["summary"] or ""
            entities = json.loads(row["entities_json"] or "[]")
            text_tokens = set(self._split_tokens(text))
            text_tokens.update(self._split_tokens(summary))
            for entity in entities:
                text_tokens.update(self._split_tokens(str(entity)))
            overlap = len(query_tokens & text_tokens)
            lexical_sim = overlap / (len(query_tokens) + 1e-9) if query_tokens else 0.0
            decay = self._time_decay(row["created_at"])
            importance = float(row["importance_score"] or 0.0)
            category_bonus = 0.0
            if "健康" in query or "禁忌" in query:
                category_bonus = 0.15 if row["category"] == "敏感信息" else 0.0
            elif "任务" in query or "截止" in query or "论文" in query:
                category_bonus = 0.15 if row["category"] == "业务指令" else 0.0
            final_score = lexical_sim * 0.55 + min(importance / 10.0, 1.0) * 0.25 + decay * 0.1 + category_bonus

            meta = {
                "category": row["category"],
                "importance_score": row["importance_score"],
                "emotion_type": row["emotion_type"],
                "emotion_score": row["emotion_score"],
                "dialogue_id": row["dialogue_id"],
                "timestamp": row["created_at"],
            }
            results.append(
                {
                    "text": text,
                    "metadata": meta,
                    "distance": round(1.0 - max(min(lexical_sim, 1.0), 0.0), 4),
                    "decay": round(decay, 4),
                    "final_score": round(final_score, 4),
                }
            )

        results.sort(key=lambda x: x["final_score"], reverse=True)
        return results[:top_k]

    def _split_tokens(self, text: str) -> List[str]:
        tokens = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text.lower())
        return tokens

    def _expand_query_tokens(self, query: str) -> List[str]:
        tokens = self._split_tokens(query)
        expanded = list(tokens)
        joined = query.lower()
        synonym_map = {
            "饮食禁忌": ["过敏", "花生", "健康"],
            "健康": ["医院", "过敏", "药", "复查"],
            "重要事项": ["论文", "截止", "过敏", "任务", "旅行"],
            "任务": ["论文", "截止", "kpi", "提醒"],
            "论文": ["截止", "提交", "初稿", "答辩"],
            "旅行": ["机票", "日本", "东京"],
        }
        for phrase, words in synonym_map.items():
            if phrase in joined:
                expanded.extend(words)
        return expanded

    def search_memory(self, query: str, top_k: int = 3) -> List[Dict]:
        return self.retrieve_context(query=query, top_k=top_k)

    def get_all_memories(self) -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM memories ORDER BY id DESC").fetchall()

        items = []
        for row in rows:
            items.append(
                {
                    "id": row["id"],
                    "text": row["text"],
                    "metadata": {
                        "category": row["category"],
                        "importance_score": row["importance_score"],
                        "emotion_type": row["emotion_type"],
                        "emotion_score": row["emotion_score"],
                        "dialogue_id": row["dialogue_id"],
                        "timestamp": row["created_at"],
                    },
                }
            )
        return items

    def get_user_profile(self) -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value, confidence, updated_at FROM user_profiles ORDER BY updated_at DESC").fetchall()
        return [dict(r) for r in rows]

    def clear_all_memories(self):
        try:
            with self._connect() as conn:
                conn.execute("DELETE FROM memories")
                conn.execute("DELETE FROM user_profiles")
            self.short_term_cache.clear()
            return True
        except Exception as e:
            print(f"清空记忆失败: {e}")
            return False

    def get_statistics(self) -> Dict:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) AS c FROM memories").fetchone()["c"]
            categories = conn.execute("SELECT category, COUNT(*) AS c FROM memories GROUP BY category").fetchall()
            emotions = conn.execute("SELECT emotion_type, COUNT(*) AS c FROM memories GROUP BY emotion_type").fetchall()
            profile_count = conn.execute("SELECT COUNT(*) AS c FROM user_profiles").fetchone()["c"]

        category_dist = {r["category"]: r["c"] for r in categories}
        emotion_dist = {r["emotion_type"]: r["c"] for r in emotions}

        return {
            "total_count": int(total),
            "category_distribution": category_dist,
            "emotion_distribution": emotion_dist,
            "cache_size": len(self.short_term_cache),
            "db_enabled": True,
            "profile_count": int(profile_count),
        }
