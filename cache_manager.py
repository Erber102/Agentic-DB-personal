"""
Query caching system for Agentic-Database

Provides intelligent caching for:
- Vector similarity search results
- LLM responses
- Intent classification results
- Enhanced queries
"""

import time
import hashlib
import json
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
from logging_config import get_logger


logger = get_logger('cache_manager')


@dataclass
class CacheEntry:
    """Single cache entry"""
    value: Any
    timestamp: float
    ttl: float  # Time to live in seconds


class CacheManager:
    """
    Intelligent cache manager with TTL support
    """

    def __init__(self, default_ttl: int = 3600, max_size: int = 1000):
        """
        Initialize cache manager

        Args:
            default_ttl: Default time to live in seconds (1 hour)
            max_size: Maximum number of cache entries
        """
        self.default_ttl = default_ttl
        self.max_size = max_size
        self.cache: Dict[str, CacheEntry] = {}
        self.hits = 0
        self.misses = 0

    def _generate_key(self, query: str, cache_type: str) -> str:
        """
        Generate cache key from query and cache type

        Args:
            query: Query string
            cache_type: Type of cache (vector, intent, enhancement, llm)

        Returns:
            Cache key
        """
        # Normalize query for consistent key generation
        normalized_query = query.strip().lower()
        key_string = f"{cache_type}:{normalized_query}"

        # Use hash for consistent key length
        return hashlib.md5(key_string.encode('utf-8')).hexdigest()

    def get(self, query: str, cache_type: str) -> Optional[Any]:
        """
        Get value from cache

        Args:
            query: Query string
            cache_type: Type of cache

        Returns:
            Cached value or None if not found/expired
        """
        key = self._generate_key(query, cache_type)

        if key not in self.cache:
            self.misses += 1
            return None

        entry = self.cache[key]

        # Check if entry has expired
        if time.time() - entry.timestamp > entry.ttl:
            del self.cache[key]
            self.misses += 1
            logger.debug("Cache entry expired", extra={
                'cache_type': cache_type,
                'query': query[:50] + '...' if len(query) > 50 else query
            })
            return None

        self.hits += 1
        logger.debug("Cache hit", extra={
            'cache_type': cache_type,
            'query': query[:50] + '...' if len(query) > 50 else query
        })
        return entry.value

    def set(self, query: str, cache_type: str, value: Any, ttl: Optional[int] = None) -> None:
        """
        Set value in cache

        Args:
            query: Query string
            cache_type: Type of cache
            value: Value to cache
            ttl: Time to live in seconds (uses default if None)
        """
        # Check cache size and evict if necessary
        if len(self.cache) >= self.max_size:
            self._evict_oldest()

        key = self._generate_key(query, cache_type)
        ttl_value = ttl if ttl is not None else self.default_ttl

        self.cache[key] = CacheEntry(
            value=value,
            timestamp=time.time(),
            ttl=ttl_value
        )

        logger.debug("Cache set", extra={
            'cache_type': cache_type,
            'query': query[:50] + '...' if len(query) > 50 else query,
            'ttl': ttl_value
        })

    def _evict_oldest(self) -> None:
        """Evict oldest cache entry"""
        if not self.cache:
            return

        # Find oldest entry
        oldest_key = min(self.cache.keys(),
                        key=lambda k: self.cache[k].timestamp)

        del self.cache[oldest_key]
        logger.debug("Evicted oldest cache entry")

    def clear(self) -> None:
        """Clear all cache entries"""
        self.cache.clear()
        self.hits = 0
        self.misses = 0
        logger.info("Cache cleared")

    def get_stats(self) -> Dict[str, Any]:
        """
        Get cache statistics

        Returns:
            Cache statistics
        """
        total_requests = self.hits + self.misses
        hit_rate = self.hits / total_requests if total_requests > 0 else 0

        return {
            'total_entries': len(self.cache),
            'max_size': self.max_size,
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': hit_rate,
            'memory_usage': len(str(self.cache))
        }

    def invalidate(self, query: str, cache_type: str) -> bool:
        """
        Invalidate specific cache entry

        Args:
            query: Query string
            cache_type: Type of cache

        Returns:
            True if entry was found and removed
        """
        key = self._generate_key(query, cache_type)

        if key in self.cache:
            del self.cache[key]
            logger.debug("Cache entry invalidated", extra={
                'cache_type': cache_type,
                'query': query[:50] + '...' if len(query) > 50 else query
            })
            return True

        return False


# Global cache instance
cache_manager = CacheManager()


def cache_vector_search(query: str, results: Any, ttl: int = 1800) -> None:
    """Cache vector search results (30 minutes)"""
    cache_manager.set(query, 'vector_search', results, ttl)


def get_cached_vector_search(query: str) -> Optional[Any]:
    """Get cached vector search results"""
    return cache_manager.get(query, 'vector_search')


def cache_intent_classification(query: str, intent_result: Any, ttl: int = 3600) -> None:
    """Cache intent classification results (1 hour)"""
    cache_manager.set(query, 'intent_classification', intent_result, ttl)


def get_cached_intent_classification(query: str) -> Optional[Any]:
    """Get cached intent classification results"""
    return cache_manager.get(query, 'intent_classification')


def cache_enhanced_query(query: str, enhanced_query: str, ttl: int = 3600) -> None:
    """Cache enhanced query (1 hour)"""
    cache_manager.set(query, 'enhanced_query', enhanced_query, ttl)


def get_cached_enhanced_query(query: str) -> Optional[str]:
    """Get cached enhanced query"""
    return cache_manager.get(query, 'enhanced_query')


def cache_llm_response(query: str, response: Any, ttl: int = 3600) -> None:
    """Cache LLM response (1 hour)"""
    cache_manager.set(query, 'llm_response', response, ttl)


def get_cached_llm_response(query: str) -> Optional[Any]:
    """Get cached LLM response"""
    return cache_manager.get(query, 'llm_response')


def get_cache_stats() -> Dict[str, Any]:
    """Get cache statistics"""
    return cache_manager.get_stats()


def clear_cache() -> None:
    """Clear all cache"""
    cache_manager.clear()


def invalidate_cache_entry(query: str, cache_type: str) -> bool:
    """Invalidate specific cache entry"""
    return cache_manager.invalidate(query, cache_type)