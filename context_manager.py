"""
上下文管理器

功能：
1. 存储和管理用户背景信息
2. 跟踪对话中的实体
3. 提供相关上下文用于查询增强
"""

from typing import List, Dict, Optional
from dataclasses import dataclass
from datetime import datetime
import re


@dataclass
class ContextEntry:
    """上下文条目"""
    text: str  # 上下文文本
    timestamp: datetime  # 创建时间
    entities: List[str]  # 相关实体
    topic: str  # 主题分类


@dataclass
class Entity:
    """实体信息"""
    name: str  # 实体名称
    entity_type: str  # 实体类型（person, concept, field等）
    mentions: int  # 提及次数
    last_mentioned: datetime  # 最后提及时间


class ContextManager:
    """
    上下文管理器，负责存储和管理对话上下文
    """

    def __init__(self, max_context_entries: int = 10, max_entities: int = 50):
        """
        初始化上下文管理器

        Args:
            max_context_entries: 最大上下文条目数
            max_entities: 最大实体跟踪数
        """
        self.max_context_entries = max_context_entries
        self.max_entities = max_entities
        self.context_entries: List[ContextEntry] = []
        self.entities: Dict[str, Entity] = {}
        self.current_topic: Optional[str] = None

    def add_context(self, context_text: str, topic: str = "general") -> None:
        """
        添加上下文信息

        Args:
            context_text: 上下文文本
            topic: 主题分类
        """
        if not context_text.strip():
            return

        # 提取实体
        entities = self._extract_entities_from_text(context_text)

        # 创建上下文条目
        entry = ContextEntry(
            text=context_text.strip(),
            timestamp=datetime.now(),
            entities=entities,
            topic=topic
        )

        # 添加到上下文列表
        self.context_entries.append(entry)

        # 更新实体跟踪
        self._update_entities(entities)

        # 更新当前主题
        if topic != "general":
            self.current_topic = topic

        # 限制上下文条目数量
        if len(self.context_entries) > self.max_context_entries:
            self.context_entries.pop(0)

        print(f"📝 [Context Manager] 添加上下文: '{context_text[:50]}...' (主题: {topic})")

    def get_relevant_context(self, query: str, max_contexts: int = 3) -> str:
        """
        获取与查询相关的上下文

        Args:
            query: 查询文本
            max_contexts: 最大返回上下文数量

        Returns:
            str: 相关的上下文信息
        """
        if not self.context_entries:
            return ""

        # 提取查询中的关键词
        query_keywords = self._extract_keywords(query)

        # 计算每个上下文的相关性分数
        scored_contexts = []
        for entry in self.context_entries:
            score = self._calculate_relevance_score(entry, query_keywords)
            scored_contexts.append((score, entry))

        # 按相关性排序并选择最相关的
        scored_contexts.sort(key=lambda x: x[0], reverse=True)
        relevant_contexts = scored_contexts[:max_contexts]

        # 构建上下文字符串
        context_parts = []
        for score, entry in relevant_contexts:
            if score > 0.1:  # 只有相关性较高的上下文才被包含
                context_parts.append(entry.text)

        return " ".join(context_parts)

    def get_active_entities(self) -> List[str]:
        """
        获取活跃实体（最近提及的实体）

        Returns:
            List[str]: 活跃实体列表
        """
        # 按最后提及时间排序
        sorted_entities = sorted(
            self.entities.values(),
            key=lambda x: x.last_mentioned,
            reverse=True
        )

        # 返回最近提及的实体
        return [entity.name for entity in sorted_entities[:10]]

    def clear_context(self) -> None:
        """清空所有上下文"""
        self.context_entries.clear()
        self.entities.clear()
        self.current_topic = None
        print("🧹 [Context Manager] 已清空所有上下文")

    def get_context_summary(self) -> Dict:
        """
        获取上下文摘要

        Returns:
            Dict: 上下文摘要信息
        """
        return {
            "total_contexts": len(self.context_entries),
            "total_entities": len(self.entities),
            "current_topic": self.current_topic,
            "recent_entities": self.get_active_entities()[:5],
            "context_previews": [entry.text[:50] + "..." for entry in self.context_entries[-3:]]
        }

    def _extract_entities_from_text(self, text: str) -> List[str]:
        """
        从文本中提取实体

        Args:
            text: 输入文本

        Returns:
            List[str]: 提取的实体列表
        """
        # 简单的实体提取规则（在实际应用中可以使用更复杂的NLP方法）
        entities = []

        # 提取人名（大写字母开头的单词序列）
        name_pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
        names = re.findall(name_pattern, text)
        entities.extend(names)

        # 提取技术术语（包含特定关键词）
        tech_terms = [
            "RAG", "LLM", "AI", "machine learning", "deep learning",
            "reinforcement learning", "transformer", "GPT", "LangChain",
            "retrieval", "generation", "embedding", "vector"
        ]

        for term in tech_terms:
            if term.lower() in text.lower():
                entities.append(term)

        # 去重
        return list(set(entities))

    def _extract_keywords(self, text: str) -> List[str]:
        """
        从文本中提取关键词

        Args:
            text: 输入文本

        Returns:
            List[str]: 关键词列表
        """
        # 简单的关键词提取（在实际应用中可以使用TF-IDF等方法）
        words = re.findall(r'\b\w+\b', text.lower())

        # 过滤停用词
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'can', 'what', 'who', 'where', 'when', 'why',
            'how', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it',
            'we', 'they', 'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his',
            'its', 'our', 'their', 'mine', 'yours', 'hers', 'ours', 'theirs'
        }

        keywords = [word for word in words if word not in stop_words and len(word) > 2]
        return list(set(keywords))

    def _calculate_relevance_score(self, context_entry: ContextEntry, query_keywords: List[str]) -> float:
        """
        计算上下文条目与查询的相关性分数

        Args:
            context_entry: 上下文条目
            query_keywords: 查询关键词

        Returns:
            float: 相关性分数 (0-1)
        """
        if not query_keywords:
            return 0.0

        # 关键词匹配分数
        keyword_score = 0.0
        context_text_lower = context_entry.text.lower()

        for keyword in query_keywords:
            if keyword in context_text_lower:
                keyword_score += 1.0

        keyword_score = keyword_score / len(query_keywords)

        # 实体匹配分数
        entity_score = 0.0
        context_entities_lower = [entity.lower() for entity in context_entry.entities]

        for keyword in query_keywords:
            if keyword in context_entities_lower:
                entity_score += 1.0

        entity_score = entity_score / len(query_keywords) if query_keywords else 0.0

        # 时间衰减因子（越新的上下文权重越高）
        time_diff = (datetime.now() - context_entry.timestamp).total_seconds()
        time_factor = max(0, 1 - time_diff / 3600)  # 1小时内线性衰减

        # 综合分数
        total_score = (keyword_score * 0.6 + entity_score * 0.4) * time_factor

        return total_score

    def _update_entities(self, entities: List[str]) -> None:
        """
        更新实体跟踪信息

        Args:
            entities: 新识别的实体列表
        """
        current_time = datetime.now()

        for entity_name in entities:
            if entity_name in self.entities:
                # 更新现有实体
                self.entities[entity_name].mentions += 1
                self.entities[entity_name].last_mentioned = current_time
            else:
                # 添加新实体
                entity_type = self._classify_entity_type(entity_name)
                self.entities[entity_name] = Entity(
                    name=entity_name,
                    entity_type=entity_type,
                    mentions=1,
                    last_mentioned=current_time
                )

        # 限制实体数量
        if len(self.entities) > self.max_entities:
            # 按最后提及时间排序，移除最旧的实体
            sorted_entities = sorted(
                self.entities.items(),
                key=lambda x: x[1].last_mentioned
            )
            entities_to_remove = sorted_entities[:len(self.entities) - self.max_entities]
            for entity_name, _ in entities_to_remove:
                del self.entities[entity_name]

    def _classify_entity_type(self, entity_name: str) -> str:
        """
        分类实体类型

        Args:
            entity_name: 实体名称

        Returns:
            str: 实体类型
        """
        # 简单的基于规则的分类
        if re.match(r'^[A-Z][a-z]+\s+[A-Z][a-z]+$', entity_name):
            return "person"
        elif entity_name.upper() == entity_name and len(entity_name) <= 5:
            return "acronym"
        elif any(tech_term in entity_name.lower() for tech_term in [
            'learning', 'network', 'model', 'algorithm', 'system'
        ]):
            return "concept"
        else:
            return "general"


# 测试函数
if __name__ == "__main__":
    # 创建测试实例
    context_mgr = ContextManager()

    # 测试添加上下文
    context_mgr.add_context("Pieter Abbeel是加州大学伯克利分校的教授，专注于强化学习和机器人技术。", "professor_info")
    context_mgr.add_context("Retrieval-Augmented Generation (RAG) 是一种结合检索和生成的AI技术。", "tech_concept")

    # 测试获取相关上下文
    relevant_context = context_mgr.get_relevant_context("Pieter Abbeel的研究方向是什么？")
    print(f"相关上下文: {relevant_context}")

    # 测试获取活跃实体
    active_entities = context_mgr.get_active_entities()
    print(f"活跃实体: {active_entities}")

    # 测试获取摘要
    summary = context_mgr.get_context_summary()
    print(f"上下文摘要: {summary}")