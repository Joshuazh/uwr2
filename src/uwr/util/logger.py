import logging
import os
from logging.handlers import RotatingFileHandler
from typing import Optional

# Define a function to set up the logger
def setup_logger(name: str, log_file: Optional[str] = None, level: int = logging.INFO):
    """
    Sets up a logger with optional file handler and console output.

    Args:
        name (str): Name of the logger.
        log_file (Optional[str]): Path to the log file. If None, no file logging is performed.
        level (int): Logging level (e.g., logging.INFO, logging.DEBUG).

    Returns:
        logging.Logger: Configured logger instance.
    """
    # Create a logger
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Create a console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    ))
    logger.addHandler(console_handler)

    # Optionally add a file handler
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = RotatingFileHandler(log_file, maxBytes=5 * 1024 * 1024, backupCount=3)
        file_handler.setFormatter(logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        ))
        logger.addHandler(file_handler)

    return logger

# Example usage
if __name__ == "__main__":
    logger = setup_logger("example", "logs/example.log")
    logger.info("This is an info message.")
    logger.error("This is an error message.")
