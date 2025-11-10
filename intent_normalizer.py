"""
Intent Recognition and Query Enhancement Normalization Layer

Features:
1. Recognize intent and background information from user input
2. Deep query enhancement including pronoun replacement and context integration
3. Medium-grain intent classification
"""

import re
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException

from llm_provider import router_llm
from context_manager import ContextManager
from logging_config import get_logger, log_with_context
from cache_manager import (
    get_cached_intent_classification,
    cache_intent_classification,
    get_cached_enhanced_query,
    cache_enhanced_query,
    get_cache_stats
)


# Setup logger for this module
logger = get_logger('intent_normalizer')


@dataclass
class IntentResult:
    """Intent recognition result"""
    intent_type: str  # Intent type
    confidence: float  # Confidence score
    query_text: str  # Extracted question text
    background_text: Optional[str]  # Extracted background text
    entities: List[str]  # Recognized entities
    enhanced_query: str  # Enhanced query


@dataclass
class IntentCategories:
    """Intent category definitions"""
    ACADEMIC_QUERY = "academic_query"  # Academic queries: paper content, technical concepts
    DATA_QUERY = "data_query"  # Data queries: professor info, publication statistics
    CONCEPT_EXPLANATION = "concept_explanation"  # Concept explanation: technical terms
    MIXED_QUERY = "mixed_query"  # Mixed queries: require multiple information sources
    GENERAL_QUESTION = "general_question"  # General questions: not in specific categories


class IntentNormalizer:
    """
    Intent recognition and query enhancement processor
    """

    def __init__(self, context_manager: ContextManager):
        self.context_manager = context_manager
        self.setup_prompts()

    def setup_prompts(self):
        """Setup LLM prompt templates"""

        # Intent classification prompt
        self.intent_classification_prompt = PromptTemplate(
            template="""Please analyze the intent of the following user input and classify it into one of the following categories:

Category definitions:
- academic_query: Queries about paper content, AI concepts, technical details
- data_query: Queries about professor information, publications, research areas
- concept_explanation: Requests to explain technical terms or concepts
- mixed_query: Complex queries requiring multiple information sources
- general_question: Other questions not in the above categories

User input: {user_input}

Please return the analysis result in JSON format:
{{
    "intent_type": "category_name",
    "confidence": confidence_score_between_0.0_and_1.0,
    "query_text": "extracted_question_text",
    "background_text": "extracted_background_text_or_empty_string",
    "entities": ["list_of_recognized_entities"]
}}

Return only JSON format, no other content.""",
            input_variables=["user_input"]
        )

        # Query enhancement prompt
        self.query_enhancement_prompt = PromptTemplate(
            template="""Please deeply enhance the query based on the following information:

Original query: {original_query}
Background information: {background_info}
Context entities: {context_entities}

Please perform the following enhancement operations:
1. Replace all pronouns (he/she/it/this/that) with specific entities
2. Add relevant terms and context information
3. Optimize query structure to better express user intent
4. Make the query more specific and retrievable

Return the enhanced query text only, no explanations.""",
            input_variables=["original_query", "background_info", "context_entities"]
        )

        # Entity extraction prompt
        self.entity_extraction_prompt = PromptTemplate(
            template="""Please extract all mentioned entities from the following text:

Text: {text}

Entity types include:
- Person names (professors, researchers)
- Technical concepts (AI terms, method names)
- Research areas
- Publication titles

Please return the entity list in JSON array format:
["entity1", "entity2", ...]

Return only JSON array, no other content.""",
            input_variables=["text"]
        )

    def process_input(self, user_input: str) -> IntentResult:
        """
        Main function to process user input

        Args:
            user_input: Raw user input

        Returns:
            IntentResult: Processing result
        """
        logger.info("Processing user input", extra={
            'user_input': user_input,
            'input_length': len(user_input)
        })

        # Check cache for enhanced query first
        cached_enhanced_query = get_cached_enhanced_query(user_input)
        if cached_enhanced_query:
            logger.info("Using cached enhanced query", extra={
                'original_query': user_input,
                'cached_query': cached_enhanced_query
            })
            # Return cached result
            return IntentResult(
                intent_type="cached",
                confidence=1.0,
                query_text=user_input,
                background_text="",
                entities=[],
                enhanced_query=cached_enhanced_query
            )

        # Step 1: Intent classification
        intent_result = self.classify_intent(user_input)

        # Step 2: If there is background information, add to context manager
        if intent_result.background_text:
            self.context_manager.add_context(intent_result.background_text)
            logger.debug("Added background context", extra={
                'background_text': intent_result.background_text
            })
        else:
            # If no explicit background info, add entire input as context
            # This captures entities for subsequent pronoun replacement
            self.context_manager.add_context(user_input)

        # Step 3: Get relevant context
        relevant_context = self.context_manager.get_relevant_context(intent_result.query_text)

        # Step 4: Query enhancement
        enhanced_query = self.enhance_query(
            intent_result.query_text,
            relevant_context,
            intent_result.entities
        )

        intent_result.enhanced_query = enhanced_query

        # Cache the enhanced query
        cache_enhanced_query(user_input, enhanced_query)

        # Log processing results
        logger.info("Intent processing completed", extra={
            'intent_type': intent_result.intent_type,
            'confidence': intent_result.confidence,
            'original_query': intent_result.query_text,
            'enhanced_query': enhanced_query,
            'entities_count': len(intent_result.entities),
            'has_background': bool(intent_result.background_text)
        })

        return intent_result

    def classify_intent(self, text: str) -> IntentResult:
        """
        Classify user input intent

        Args:
            text: User input text

        Returns:
            IntentResult: Intent recognition result
        """
        # Check cache first
        cached_intent = get_cached_intent_classification(text)
        if cached_intent:
            logger.info("Using cached intent classification", extra={
                'input_text': text,
                'cached_intent': cached_intent.intent_type
            })
            return cached_intent

        try:
            # Create intent classification chain
            intent_chain = self.intent_classification_prompt | router_llm
            response = intent_chain.invoke({"user_input": text})

            # Parse JSON response
            import json
            try:
                # Try to extract JSON from response content
                content = response.content if hasattr(response, 'content') else str(response)

                # Clean response, extract JSON part
                json_match = re.search(r'\{.*\}', content, re.DOTALL)
                if json_match:
                    intent_data = json.loads(json_match.group())
                else:
                    # If no JSON found, use default values
                    intent_data = {
                        "intent_type": IntentCategories.GENERAL_QUESTION,
                        "confidence": 0.5,
                        "query_text": text,
                        "background_text": "",
                        "entities": []
                    }
            except json.JSONDecodeError:
                # JSON parsing failed, use default values
                intent_data = {
                    "intent_type": IntentCategories.GENERAL_QUESTION,
                    "confidence": 0.5,
                    "query_text": text,
                    "background_text": "",
                    "entities": []
                }

            intent_result = IntentResult(
                intent_type=intent_data.get("intent_type", IntentCategories.GENERAL_QUESTION),
                confidence=float(intent_data.get("confidence", 0.5)),
                query_text=intent_data.get("query_text", text),
                background_text=intent_data.get("background_text", ""),
                entities=intent_data.get("entities", []),
                enhanced_query=""  # Will be populated in subsequent steps
            )

            # Cache the intent result
            cache_intent_classification(text, intent_result)

            return intent_result

        except Exception as e:
            logger.error("Intent classification failed", extra={
                'error': str(e),
                'input_text': text
            })
            # Return default result on error
            return IntentResult(
                intent_type=IntentCategories.GENERAL_QUESTION,
                confidence=0.5,
                query_text=text,
                background_text="",
                entities=[],
                enhanced_query=text
            )

    def enhance_query(self, query: str, background_info: str, entities: List[str]) -> str:
        """
        Deep query enhancement

        Args:
            query: Original query
            background_info: Background information
            entities: Related entities

        Returns:
            str: Enhanced query
        """
        # Even without explicit background info, try basic pronoun replacement and query optimization
        if not background_info and not entities:
            # Get active entities for pronoun replacement
            active_entities = self.context_manager.get_active_entities()
            if active_entities:
                # Use active entities for basic pronoun replacement
                enhanced_query = self._basic_pronoun_replacement(query, active_entities)
                if enhanced_query != query:
                    return enhanced_query
            return query

        try:
            # Create query enhancement chain
            enhance_chain = self.query_enhancement_prompt | router_llm

            response = enhance_chain.invoke({
                "original_query": query,
                "background_info": background_info,
                "context_entities": ", ".join(entities)
            })

            enhanced_query = response.content if hasattr(response, 'content') else str(response)

            # Clean response, remove possible additional explanations
            enhanced_query = enhanced_query.strip()
            if enhanced_query.startswith('"') and enhanced_query.endswith('"'):
                enhanced_query = enhanced_query[1:-1]

            return enhanced_query

        except Exception as e:
            logger.error("Query enhancement failed", extra={
                'error': str(e),
                'original_query': query,
                'background_info_length': len(background_info) if background_info else 0,
                'entities_count': len(entities)
            })
            return query

    def _basic_pronoun_replacement(self, query: str, entities: List[str]) -> str:
        """
        Basic pronoun replacement

        Args:
            query: Original query
            entities: Active entity list

        Returns:
            str: Replaced query
        """
        if not entities:
            return query

        # Simple pronoun replacement rules
        pronoun_mapping = {
            "他": entities[0],
            "她": entities[0],
            "它": entities[0],
            "这个": entities[0],
            "那个": entities[0],
            "他们": entities[0],
            "她们": entities[0]
        }

        enhanced_query = query
        for pronoun, replacement in pronoun_mapping.items():
            if pronoun in enhanced_query:
                enhanced_query = enhanced_query.replace(pronoun, replacement)

        return enhanced_query

    def extract_entities(self, text: str) -> List[str]:
        """
        Extract entities from text

        Args:
            text: Input text

        Returns:
            List[str]: Entity list
        """
        try:
            # Create entity extraction chain
            entity_chain = self.entity_extraction_prompt | router_llm
            response = entity_chain.invoke({"text": text})

            # Parse JSON response
            import json
            content = response.content if hasattr(response, 'content') else str(response)

            json_match = re.search(r'\[.*\]', content, re.DOTALL)
            if json_match:
                entities = json.loads(json_match.group())
                return entities
            else:
                return []

        except Exception as e:
            logger.error("Entity extraction failed", extra={
                'error': str(e),
                'input_text': text
            })
            return []


# Test function
if __name__ == "__main__":
    from context_manager import ContextManager

    # Create test instance
    context_mgr = ContextManager()
    normalizer = IntentNormalizer(context_mgr)

    # Test cases
    test_inputs = [
        "我想了解Pieter Abbeel的研究，他的主要贡献是什么？",
        "关于强化学习，我想知道它在机器人控制中的应用",
        "帮我查一下2023年有多少出版物",
        "什么是Retrieval-Augmented Generation？请详细解释"
    ]

    for test_input in test_inputs:
        print("\n" + "="*60)
        result = normalizer.process_input(test_input)
        print(f"Test input: {test_input}")
        print(f"Intent type: {result.intent_type}")
        print(f"Enhanced query: {result.enhanced_query}")