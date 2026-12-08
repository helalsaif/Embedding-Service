from __future__ import annotations

from pathlib import Path

from eval.common.logparse import parse_request_logs, summarize_server_latency

REQUEST_A = (
    '{"timestamp": "2026-07-18T12:40:50.006815+00:00", "model_name": "minilm", '
    '"text_len": 256, "latency_ms": 5.0, "cache_hit": false}'
)
REQUEST_B = (
    '{"timestamp": "2026-07-18T12:40:50.015264+00:00", "model_name": "minilm", '
    '"text_len": 256, "latency_ms": 7.0, "cache_hit": true}'
)
ACCESS_LINE = 'INFO:     172.20.0.1:34140 - "POST /embed HTTP/1.1" 200 OK'


def test_parses_lines_with_docker_compose_prefix(tmp_path: Path) -> None:
    log = tmp_path / "prefixed.log"
    log.write_text(
        "\n".join(
            [
                f"embedding-service-1  | {REQUEST_A}",
                f"embedding-service-1  | {ACCESS_LINE}",
                f"embedding-service-1  | {REQUEST_B}",
            ]
        ),
        encoding="utf-8",
    )

    df = parse_request_logs(log)

    assert len(df) == 2
    assert df["latency_ms"].tolist() == [5.0, 7.0]
    assert df["cache_hit"].tolist() == [False, True]


def test_parses_lines_without_prefix(tmp_path: Path) -> None:
    log = tmp_path / "plain.log"
    log.write_text("\n".join([REQUEST_A, ACCESS_LINE, REQUEST_B]), encoding="utf-8")

    df = parse_request_logs(log)

    assert len(df) == 2


def test_prefixed_and_plain_logs_summarize_identically(tmp_path: Path) -> None:
    plain = tmp_path / "plain.log"
    prefixed = tmp_path / "prefixed.log"
    plain.write_text("\n".join([REQUEST_A, REQUEST_B]), encoding="utf-8")
    prefixed.write_text(
        "\n".join(f"embedding-service-1  | {line}" for line in [REQUEST_A, REQUEST_B]),
        encoding="utf-8",
    )

    assert summarize_server_latency(parse_request_logs(plain)) == summarize_server_latency(
        parse_request_logs(prefixed)
    )
