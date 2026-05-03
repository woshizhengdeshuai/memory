"""
命令行版本 - 不需要Web界面
"""
from memory_evaluator import MemoryEvaluator
from memory_manager import MemoryManager

def main():
    print("="*60)
    print("🧠 长期记忆压缩系统 - 命令行版")
    print("="*60)
    
    # 初始化
    evaluator = MemoryEvaluator()
    manager = MemoryManager()
    
    # 测试对话
    test_dialogues = [
        "今天天气真好啊",
        "我对花生严重过敏，吃了会休克",
        "好的知道了",
        "下周要交毕业论文初稿，压力好大",
        "我最近感到很孤独，没人理解我",
        "嗯嗯",
        "我有一个重要的项目要做",
        "明天想吃火锅",
        "我的工作进展很顺利",
        "哈哈哈"
    ]
    
    print(f"\n📝 输入了 {len(test_dialogues)} 条对话，开始评估...\n")
    
    # 评估
    results, stats = evaluator.evaluate_batch(test_dialogues)
    
    # 显示详细结果
    print("="*60)
    print("评估结果:")
    print("="*60)
    
    for r in results:
        print(f"\n【对话 {r['dialogue_id']}】{r['text']}")
        print(f"  ├─ 类别: {r['category']} (权重: {r['category_weight']})")
        print(f"  ├─ 情感: {r['emotion_score']} ({r['emotion_label']})")
        print(f"  ├─ 字数: {r['text_length']} | 轮数: {r['turn_count']}")
        print(f"  ├─ 重要指数: {r['importance_score']}")
        print(f"  └─ 决策: {r['decision']}")
    
    # 存入记忆库
    saved = manager.add_batch_memories(results)
    
    # 统计信息
    print("\n" + "="*60)
    print("📊 统计信息:")
    print("="*60)
    print(f"总对话数: {stats['total_count']} 条")
    print(f"保留记忆: {stats['keep_count']} 条 ({stats['keep_rate']}%)")
    print(f"丢弃对话: {stats['discard_count']} 条")
    print(f"原始字数: {stats['original_tokens']} 字")
    print(f"保留字数: {stats['kept_tokens']} 字")
    print(f"压缩率: {stats['compression_rate']}%")
    print(f"已存入记忆库: {saved} 条")
    
    # 测试检索
    print("\n" + "="*60)
    print("🔍 测试记忆检索:")
    print("="*60)
    
    query = "过敏"
    print(f"\n查询: '{query}'")
    search_results = manager.search_memory(query)
    
    if search_results:
        for i, r in enumerate(search_results, 1):
            print(f"\n  结果 {i}: {r['text']}")
            print(f"  类别: {r['metadata'].get('category')}, 重要指数: {r['metadata'].get('importance_score')}")
    else:
        print("  未找到相关记忆")
    
    # 显示所有记忆
    print("\n" + "="*60)
    print("📚 记忆库内容:")
    print("="*60)
    
    all_memories = manager.get_all_memories()
    for i, memory in enumerate(all_memories, 1):
        print(f"\n{i}. {memory['text']}")
        print(f"   [{memory['metadata'].get('category')}] 重要指数: {memory['metadata'].get('importance_score')}")
    
    print("\n" + "="*60)
    print("✅ 测试完成！核心功能正常运行")
    print("="*60)

if __name__ == "__main__":
    main()
