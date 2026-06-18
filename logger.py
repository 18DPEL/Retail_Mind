import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Always log to a file in the workspace directory under "logs"
LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "retailmind.log"

# Create a logger
logger = logging.getLogger("RetailMind")
logger.setLevel(logging.INFO)

# Prevent duplicate handlers if imported multiple times
if not logger.handlers:
    # Formatter configuration
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(name)s.%(funcName)s:%(lineno)d]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # File handler: 5 MB limit, max 3 backups
    file_handler = RotatingFileHandler(
        LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.INFO)

    # Console handler for real-time stdout visibility
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)

    # Attach handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

logger.info("RetailMind logger initialized successfully.")
