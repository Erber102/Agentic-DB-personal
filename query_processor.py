"""
查询处理流水线

功能：
1. 文本清理和标准化
2. 查询重写和优化
3. 拼写纠正和术语标准化
"""

import re
from typing import List, Dict, Tuple
from dataclasses import dataclass


@dataclass
class ProcessingResult:
    """查询处理结果"""
    original_query: str  # 原始查询
    cleaned_query: str  # 清理后的查询
    normalized_query: str  # 标准化查询
    entities: List[str]  # 识别的实体
    processing_steps: List[str]  # 处理步骤记录


class QueryProcessor:
    """
    查询处理流水线，负责查询的清理、标准化和优化
    """

    def __init__(self):
        self.setup_processing_rules()

    def setup_processing_rules(self):
        """设置处理规则"""
        # 常见拼写错误映射
        self.spelling_corrections = {
            "langchain": "LangChain",
            "rag": "RAG",
            "llm": "LLM",
            "ai": "AI",
            "gpt": "GPT",
            "bert": "BERT",
            "transformer": "Transformer",
            "reinforcement learning": "Reinforcement Learning",
            "machine learning": "Machine Learning",
            "deep learning": "Deep Learning",
            "natural language processing": "Natural Language Processing",
            "computer vision": "Computer Vision"
        }

        # 领域特定术语扩展
        self.term_expansions = {
            "RAG": ["Retrieval-Augmented Generation", "retrieval generation"],
            "LLM": ["Large Language Model", "language model"],
            "GPT": ["Generative Pre-trained Transformer"],
            "BERT": ["Bidirectional Encoder Representations from Transformers"],
            "transformer": ["transformer architecture", "attention mechanism"],
            "reinforcement learning": ["RL", "reward learning"],
            "machine learning": ["ML", "statistical learning"],
            "deep learning": ["neural networks", "deep neural networks"]
        }

        # 同义词映射
        self.synonyms = {
            "professor": ["researcher", "academic", "faculty"],
            "paper": ["publication", "article", "research paper"],
            "study": ["research", "work", "investigation"],
            "method": ["approach", "technique", "algorithm"],
            "model": ["system", "framework", "architecture"],
            "concept": ["idea", "notion", "principle"],
            "explain": ["describe", "elaborate", "clarify"],
            "how": ["method", "process", "approach"],
            "what": ["definition", "meaning", "concept"],
            "why": ["reason", "purpose", "rationale"]
        }

    def process_query(self, query: str) -> ProcessingResult:
        """
        处理查询的主函数

        Args:
            query: 原始查询

        Returns:
            ProcessingResult: 处理结果
        """
        processing_steps = []

        # 步骤1: 文本清理
        cleaned_query = self._clean_text(query)
        processing_steps.append(f"清理: '{query}' → '{cleaned_query}'")

        # 步骤2: 拼写纠正
        corrected_query = self._correct_spelling(cleaned_query)
        if corrected_query != cleaned_query:
            processing_steps.append(f"拼写纠正: '{cleaned_query}' → '{corrected_query}'")

        # 步骤3: 实体识别
        entities = self._extract_entities(corrected_query)
        processing_steps.append(f"识别实体: {entities}")

        # 步骤4: 查询标准化
        normalized_query = self._normalize_query(corrected_query)
        if normalized_query != corrected_query:
            processing_steps.append(f"标准化: '{corrected_query}' → '{normalized_query}'")

        # 步骤5: 术语扩展
        expanded_query = self._expand_terms(normalized_query)
        if expanded_query != normalized_query:
            processing_steps.append(f"术语扩展: '{normalized_query}' → '{expanded_query}'")

        return ProcessingResult(
            original_query=query,
            cleaned_query=cleaned_query,
            normalized_query=expanded_query,
            entities=entities,
            processing_steps=processing_steps
        )

    def _clean_text(self, text: str) -> str:
        """
        清理文本

        Args:
            text: 输入文本

        Returns:
            str: 清理后的文本
        """
        # 移除多余空格
        cleaned = re.sub(r'\s+', ' ', text.strip())

        # 标准化标点符号
        cleaned = re.sub(r'[，。；：！？]', lambda x: {
            '，': ',', '。': '.', '；': ';', '：': ':', '！': '!', '？': '?'
        }[x.group()], cleaned)

        # 移除特殊字符但保留基本标点
        cleaned = re.sub(r'[^\w\s.,!?;:-]', '', cleaned)

        return cleaned

    def _correct_spelling(self, text: str) -> str:
        """
        纠正拼写错误

        Args:
            text: 输入文本

        Returns:
            str: 纠正后的文本
        """
        corrected = text

        # 应用拼写纠正规则
        for wrong, correct in self.spelling_corrections.items():
            # 使用单词边界确保完整单词匹配
            pattern = r'\b' + re.escape(wrong) + r'\b'
            corrected = re.sub(pattern, correct, corrected, flags=re.IGNORECASE)

        return corrected

    def _extract_entities(self, text: str) -> List[str]:
        """
        从文本中提取实体

        Args:
            text: 输入文本

        Returns:
            List[str]: 实体列表
        """
        entities = []

        # 提取技术术语
        for term in self.term_expansions.keys():
            if term.lower() in text.lower():
                entities.append(term)

        # 提取人名（大写字母开头的单词序列）
        name_pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
        names = re.findall(name_pattern, text)
        entities.extend(names)

        # 提取年份
        year_pattern = r'\b(19|20)\d{2}\b'
        years = re.findall(year_pattern, text)
        entities.extend(years)

        # 去重
        return list(set(entities))

    def _normalize_query(self, query: str) -> str:
        """
        标准化查询

        Args:
            query: 输入查询

        Returns:
            str: 标准化后的查询
        """
        normalized = query

        # 标准化问句开头
        question_starts = [
            (r'^我想知道', 'What is'),
            (r'^请告诉我', 'Tell me about'),
            (r'^帮我查一下', 'Find information about'),
            (r'^请问', ''),
            (r'^我想了解', 'I want to know about')
        ]

        for pattern, replacement in question_starts:
            if re.match(pattern, normalized):
                normalized = re.sub(pattern, replacement, normalized)
                break

        # 标准化问句结尾
        if not normalized.endswith('?'):
            # 检查是否是疑问句
            question_words = ['what', 'who', 'where', 'when', 'why', 'how', 'which']
            if any(normalized.lower().startswith(word) for word in question_words):
                normalized += '?'

        # 首字母大写
        if normalized and not normalized[0].isupper():
            normalized = normalized[0].upper() + normalized[1:]

        return normalized

    def _expand_terms(self, query: str) -> str:
        """
        扩展术语

        Args:
            query: 输入查询

        Returns:
            str: 扩展后的查询
        """
        expanded = query

        # 添加术语扩展
        for term, expansions in self.term_expansions.items():
            if term.lower() in expanded.lower():
                # 在查询中添加相关术语
                expansion_text = " ".join(expansions)
                if expansion_text not in expanded:
                    expanded += f" {expansion_text}"

        # 添加同义词
        for word, synonyms in self.synonyms.items():
            pattern = r'\b' + re.escape(word) + r'\b'
            if re.search(pattern, expanded, re.IGNORECASE):
                # 添加第一个同义词
                if synonyms and synonyms[0] not in expanded.lower():
                    expanded += f" {synonyms[0]}"

        return expanded.strip()

    def rewrite_for_retrieval(self, query: str, context: str = "") -> str:
        """
        为检索优化重写查询

        Args:
            query: 原始查询
            context: 上下文信息

        Returns:
            str: 优化后的查询
        """
        # 处理原始查询
        processed = self.process_query(query)

        # 构建优化查询
        optimized_parts = []

        # 添加主要查询
        optimized_parts.append(processed.normalized_query)

        # 添加上下文关键词
        if context:
            context_keywords = self._extract_keywords_from_context(context)
            if context_keywords:
                optimized_parts.extend(context_keywords)

        # 添加实体信息
        if processed.entities:
            optimized_parts.extend(processed.entities)

        # 合并所有部分
        optimized_query = " ".join(optimized_parts)

        # 清理和去重
        words = optimized_query.split()
        unique_words = []
        seen_words = set()

        for word in words:
            if word.lower() not in seen_words:
                unique_words.append(word)
                seen_words.add(word.lower())

        return " ".join(unique_words)

    def _extract_keywords_from_context(self, context: str) -> List[str]:
        """
        从上下文中提取关键词

        Args:
            context: 上下文文本

        Returns:
            List[str]: 关键词列表
        """
        # 简单的关键词提取
        words = re.findall(r'\b\w+\b', context.lower())

        # 过滤停用词
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'can'
        }

        keywords = [word for word in words if word not in stop_words and len(word) > 3]

        # 计算词频
        from collections import Counter
        word_freq = Counter(keywords)

        # 返回频率最高的5个关键词
        return [word for word, _ in word_freq.most_common(5)]


# 测试函数
if __name__ == "__main__":
    # 创建测试实例
    processor = QueryProcessor()

    # 测试用例
    test_queries = [
        "我想知道rag是什么",
        "请告诉我pieter abbeel的研究方向",
        "帮我查一下2023年的出版物数量",
        "什么是transformer架构？",
        "langchain的主要功能有哪些"
    ]

    for test_query in test_queries:
        print("\n" + "="*60)
        result = processor.process_query(test_query)
        print(f"原始查询: {result.original_query}")
        print(f"清理后: {result.cleaned_query}")
        print(f"标准化: {result.normalized_query}")
        print(f"实体: {result.entities}")
        print("处理步骤:")
        for step in result.processing_steps:
            print(f"  - {step}")

        # 测试检索优化
        optimized = processor.rewrite_for_retrieval(test_query, "Pieter Abbeel是强化学习专家")
        print(f"检索优化: {optimized}")