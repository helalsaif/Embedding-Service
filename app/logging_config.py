import json
import logging
from datetime import datetime, timezone

REQUEST_LOGGER_NAME = "embedding.request"


class JsonLineFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        # Request logs carry a pre-built payload and are emitted verbatim
        # (plus a timestamp) so the /embed log line keeps its FIXED schema:
        # {timestamp, model_name, text_len, latency_ms, cache_hit}.
        request_log = getattr(record, "request_log", None)
        if request_log is not None:
            payload = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                **request_log,
            }
            return json.dumps(payload)

        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        return json.dumps(payload)


def configure_logging() -> None:
    root_logger = logging.getLogger()
    if root_logger.handlers:
        return

    handler = logging.StreamHandler()
    handler.setFormatter(JsonLineFormatter())

    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(handler)
