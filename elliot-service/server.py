"""Minimal HTTP server exposing Elliot ProxyRecommender over internal REST API.

Uses Python 3.8's standard-library ThreadingHTTPServer to avoid adding any
external dependencies to Elliot's pinned TensorFlow 2.3.2 environment.
"""

import json
import os
import platform
import signal
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional, Tuple

from evaluator import (
    ELLIOT_VERSION,
    EvaluationExecutionError,
    EvaluationTimeoutError,
    ValidationError,
    evaluate_proxy,
    list_supported_metrics,
)

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8001
MAX_REQUEST_BODY_BYTES = 1024 * 1024  # 1 MiB (payload contains metadata/paths only)


class ElliotRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler for /health, /metrics/supported, and /evaluate/proxy."""

    server_version = "ElliotProxyService/0.1"
    protocol_version = "HTTP/1.1"

    # Allow overriding in tests without patching module globals.
    evaluate_fn = staticmethod(evaluate_proxy)

    def _send_json(self, status: int, body: Dict[str, Any]) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> Tuple[Optional[Any], Optional[str]]:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return None, "Header Content-Length mancante"
        try:
            content_length = int(raw_length)
        except ValueError:
            return None, "Header Content-Length non valido"

        if content_length < 0:
            return None, "Header Content-Length negativo"
        if content_length > MAX_REQUEST_BODY_BYTES:
            return None, f"Payload troppo grande (limite {MAX_REQUEST_BODY_BYTES} byte)"

        raw_bytes = self.rfile.read(content_length)
        try:
            decoded = raw_bytes.decode("utf-8")
            return json.loads(decoded), None
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return None, f"JSON non valido: {exc}"

    def _clean_path(self) -> str:
        return self.path.split("?", 1)[0].rstrip("/") or "/"

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler convention)
        route = self._clean_path()
        if route == "/health":
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "elliot_version": ELLIOT_VERSION,
                    "python_version": platform.python_version(),
                },
            )
            return

        if route == "/metrics/supported":
            self._send_json(
                HTTPStatus.OK,
                {
                    "elliot_version": ELLIOT_VERSION,
                    "metrics": list_supported_metrics(),
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Endpoint non trovato"})

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler convention)
        route = self._clean_path()
        if route != "/evaluate/proxy":
            self._send_json(HTTPStatus.NOT_FOUND, {"detail": "Endpoint non trovato"})
            return

        payload, parse_error = self._read_json_body()
        if parse_error is not None:
            self._send_json(HTTPStatus.BAD_REQUEST, {"detail": parse_error})
            return

        try:
            result = self.evaluate_fn(payload)
        except ValidationError as exc:
            self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"detail": str(exc)})
            return
        except EvaluationTimeoutError as exc:
            self._send_json(HTTPStatus.GATEWAY_TIMEOUT, {"detail": str(exc)})
            return
        except EvaluationExecutionError as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {
                    "detail": str(exc),
                    "exit_code": exc.exit_code,
                    "stderr_tail": exc.stderr_tail,
                    "log_tail": exc.log_tail,
                },
            )
            return
        except Exception as exc:  # pragma: no cover - defensive fallback
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"detail": f"Errore interno imprevisto: {exc}"},
            )
            return

        self._send_json(HTTPStatus.OK, result)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        sys.stdout.write(
            "[elliot-service] %s - - [%s] %s\n"
            % (self.address_string(), self.log_date_time_string(), format % args)
        )
        sys.stdout.flush()


def create_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    return ThreadingHTTPServer((host, port), ElliotRequestHandler)


def main() -> None:
    host = os.environ.get("ELLIOT_SERVICE_HOST", DEFAULT_HOST)
    port = int(os.environ.get("ELLIOT_SERVICE_PORT", str(DEFAULT_PORT)))
    server = create_server(host=host, port=port)

    def _handle_signal(signum: int, _frame: Any) -> None:
        sys.stdout.write(f"[elliot-service] Ricevuto segnale {signum}, arresto in corso...\n")
        sys.stdout.flush()
        # Trigger shutdown from a separate thread would be needed in serve_forever;
        # raising SystemExit cleanly exits when handled around serve_forever.
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    sys.stdout.write(
        f"[elliot-service] Avviato su http://{host}:{port} "
        f"(Elliot {ELLIOT_VERSION}, Python {platform.python_version()})\n"
    )
    sys.stdout.flush()

    try:
        server.serve_forever()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        server.server_close()
        sys.stdout.write("[elliot-service] Arrestato.\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
