# 长期记忆筛选系统（毕业项目版）

## 功能概览
- 记忆价值评估：按类别权重、轮次、文本长度、情感强度打分
- 情感分析：优先模型 API，失败自动回退本地规则/SnowNLP
- 记忆管理：短期缓存（deque）+ SQLite 长期存储（memories + user_profiles）
- 检索：数据库检索（关键词 + 时间衰减 + 重要度融合）
- 对照实验：`benchmark.py` 自动输出 Recall / ROUGE-L / Token保留率 / Latency

## 快速启动
```bash
pip install -r requirements.txt
python app.py
```

访问：`http://127.0.0.1:7860`

## 情感模型 API（可选）
PowerShell:
```powershell
$env:SENTIMENT_API_KEY="your_api_key"
$env:SENTIMENT_API_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
$env:SENTIMENT_API_MODEL="qwen-plus"
$env:SENTIMENT_API_ENABLED="1"
```

不开 API 也能运行（自动本地回退）：
```powershell
$env:SENTIMENT_API_ENABLED="0"
```

## 对照实验
```bash
python benchmark.py
```

## 主要文件
- `app.py`: Gradio 前端
- `memory_evaluator.py`: 评分与保留决策
- `sentiment_analyzer.py`: 情感类型/强度分析
- `memory_manager.py`: 缓存、结构化存储、检索
- `rag_pipeline.py`: 轻量 Self-RAG 闭环
- `benchmark.py`: Baseline vs Experimental 评测
"# memory" 
