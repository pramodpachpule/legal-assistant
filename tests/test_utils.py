import logging
from src.utils import log_latency


def test_log_latency_logs(caplog):
    caplog.set_level(logging.INFO)
    logger = logging.getLogger("test_latency")

    with log_latency(logger, "test.label"):
        pass

    assert "Latency | test.label =" in caplog.text
