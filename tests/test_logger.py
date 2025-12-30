import logging
from src.logger import _file_handler, get_logger


def test_file_handler_has_formatter_and_level():
    handler = _file_handler("test.log", level=logging.ERROR)
    assert handler.level == logging.ERROR
    assert handler.formatter is not None


def test_get_logger_returns_logger():
    lg = get_logger("something")
    assert isinstance(lg, logging.Logger)
