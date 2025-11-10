"""
Structured logging configuration for Agentic-Database

Provides centralized logging configuration with:
- Structured JSON logging for production
- Colorful console output for development
- Configurable log levels
- Component-specific logging
"""

import logging
import logging.config
import json
import sys
from typing import Dict, Any
import os


class StructuredFormatter(logging.Formatter):
    """JSON formatter for structured logging"""

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON"""
        log_entry = {
            'timestamp': self.formatTime(record),
            'level': record.levelname,
            'component': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }

        # Add extra fields if present
        if hasattr(record, 'extra_fields'):
            log_entry.update(record.extra_fields)

        return json.dumps(log_entry, ensure_ascii=False)


class ColorFormatter(logging.Formatter):
    """Colorful console formatter for development"""

    # ANSI color codes
    COLORS = {
        'DEBUG': '\033[36m',      # Cyan
        'INFO': '\033[32m',       # Green
        'WARNING': '\033[33m',    # Yellow
        'ERROR': '\033[31m',      # Red
        'CRITICAL': '\033[35m',   # Magenta
        'RESET': '\033[0m'        # Reset
    }

    def format(self, record: logging.LogRecord) -> str:
        """Format log record with colors"""
        level_color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
        reset_color = self.COLORS['RESET']

        timestamp = self.formatTime(record)
        component = record.name

        # Create formatted message
        formatted_message = (
            f"{timestamp} {level_color}{record.levelname:8s}{reset_color} "
            f"[{component}] {record.getMessage()}"
        )

        return formatted_message


def setup_logging(log_level: str = "INFO", json_format: bool = False) -> None:
    """
    Setup logging configuration

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        json_format: Whether to use JSON format (for production)
    """
    # Determine if we're in development mode
    is_development = os.getenv('ENVIRONMENT', 'development').lower() == 'development'

    # Choose formatter based on environment
    if json_format or not is_development:
        formatter = StructuredFormatter()
    else:
        formatter = ColorFormatter()

    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))

    # Clear existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Add console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Configure specific loggers
    loggers_config = {
        'intent_normalizer': 'INFO',
        'context_manager': 'INFO',
        'router_v2': 'INFO',
        'tools': 'INFO',
        'agent_v2': 'INFO'
    }

    for logger_name, level in loggers_config.items():
        logger = logging.getLogger(logger_name)
        logger.setLevel(getattr(logging, level.upper()))
        logger.propagate = True  # Propagate to root logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a configured logger for a specific component

    Args:
        name: Logger name (usually __name__)

    Returns:
        Configured logger instance
    """
    return logging.getLogger(name)


def log_with_context(logger: logging.Logger, level: str, message: str,
                    **extra_fields: Any) -> None:
    """
    Log message with additional context fields

    Args:
        logger: Logger instance
        level: Log level
        message: Log message
        **extra_fields: Additional context fields
    """
    log_method = getattr(logger, level.lower())

    # Create a LogRecord with extra fields
    if extra_fields:
        # For structured logging, we need to add extra fields differently
        if hasattr(logger.handlers[0].formatter, 'COLORS'):
            # Color formatter - add fields to message
            field_str = ' '.join([f'{k}={v}' for k, v in extra_fields.items()])
            log_method(f"{message} [{field_str}]")
        else:
            # JSON formatter - use extra fields
            log_record = logger.makeRecord(
                logger.name, getattr(logging, level.upper()),
                '', 0, message, (), None, extra=extra_fields
            )
            logger.handle(log_record)
    else:
        log_method(message)


# Initialize logging when module is imported
setup_logging(
    log_level=os.getenv('LOG_LEVEL', 'INFO'),
    json_format=os.getenv('LOG_JSON', 'false').lower() == 'true'
)