"""Run real HTTP requests over loopback only, without an external test client."""

import json
import socket
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPConnection
from threading import Thread
from typing import Any

import uvicorn

from home_credit.api.app import create_app
from home_credit.config import Settings


@contextmanager
def local_server(settings: Settings | None = None) -> Iterator[int]:
    """Bind an ephemeral port before starting the server and always stop it."""
    config = uvicorn.Config(
        create_app(settings),
        host="127.0.0.1",
        port=0,
        access_log=False,
        log_level="error",
        log_config=None,
    )
    server = uvicorn.Server(config)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        worker = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 30
            while not server.started:
                if not worker.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("API startup failed")
                time.sleep(0.02)
            yield port
        finally:
            server.should_exit = True
            worker.join(timeout=10)
            if worker.is_alive():
                raise RuntimeError("API shutdown timed out")


def request(port: int, path: str, payload: Any = None) -> tuple[int, dict]:
    """Send JSON directly to the test process without honoring external proxies."""
    connection = HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        if payload is None:
            connection.request("GET", path)
        else:
            connection.request(
                "POST",
                path,
                body=json.dumps(payload),
                headers={"Content-Type": "application/json"},
            )
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        connection.close()
