import logging
import os
from logging.handlers import RotatingFileHandler
from typing import Optional

# Define a function to set up the logger
def setup_logger(name: str, level: int = logging.INFO):
    """
    Gets a logger instance for the specified name.
    
    Args:
        name (str): Name of the logger.
        level (int): Logging level (e.g., logging.INFO, logging.DEBUG).
        
    Returns:
        logging.Logger: Logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    return logger

# Example usage
if __name__ == "__main__":
    logger = setup_logger("example")
    logger.info("This is an info message.")
    logger.error("This is an error message.")
