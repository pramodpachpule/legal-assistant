import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)

FORMAT = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"


def _file_handler(filename, level=logging.INFO):
    handler = RotatingFileHandler(
        LOG_DIR / filename,
        maxBytes=5 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(FORMAT))
    return handler


def setup_logging():
    root = logging.getLogger()
    if root.handlers:
        return

    root.setLevel(logging.INFO)

    # Console
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(FORMAT))
    root.addHandler(console)

    # Global error log
    error_handler = _file_handler("error.log", logging.ERROR)
    root.addHandler(error_handler)

    # Module logs — ensure logger levels accept INFO and prevent duplicate propagation to the root
    for name, fname in (
        ("agent", "agent.log"),
        ("retriever", "retriever.log"),
        ("llm", "llm.log"),
        ("ingest", "ingest.log"),
        ("chunk", "chunk.log"),
    ):
        lg = logging.getLogger(name)
        lg.setLevel(logging.INFO)
        lg.propagate = False
        lg.addHandler(_file_handler(fname))


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
