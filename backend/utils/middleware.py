"""Request log and upload limit.

Plain ASGI middleware, so that the body of a request is never copied, logged or
written to disk on its way to the endpoint.
"""
import json
import logging
import sys
import traceback
from urllib.parse import quote

from starlette.datastructures import Headers

from backend.utils.errors import ErrorCode, error_detail

logger = logging.getLogger("backend.requests")


def setup_logging() -> None:
    """Log one line per request: time, endpoint and status. Nothing else.

    uvicorn's own access log is switched off, because it adds the client address
    and the query string.
    """
    logging.getLogger("uvicorn.access").disabled = True
    # Warns about malformed uploads by quoting parts of them
    for name in ("python_multipart", "python_multipart.multipart"):
        logging.getLogger(name).disabled = True
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%d %H:%M:%S"))
        logger.addHandler(handler)


def error_location(error: BaseException) -> str:
    """Type and place of an error, without its message: that could hold audio or feature values."""
    frames = traceback.extract_tb(error.__traceback__)
    place = f"{frames[-1].filename}:{frames[-1].lineno}" if frames else "unknown place"
    return f"{type(error).__name__} at {place}"


async def send_json(send, status: int, code: ErrorCode, message: str) -> None:
    body = json.dumps({"detail": error_detail(code, message)}).encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class RequestLog:
    """Writes the log line of every request. Must be the outermost middleware."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        # Escaped, so that a path with line breaks cannot forge log lines
        endpoint = f"{scope['method']} {quote(scope['path'])}"
        status = None

        async def send_and_note(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_and_note)
        except Exception as error:
            # Not raised again: uvicorn would log the message of the error
            logger.error("%s (%s)", endpoint, error_location(error))
            if status is None:
                await send_json(send_and_note, 500, ErrorCode.INTERNAL_ERROR, "Internal error")
        finally:
            logger.info("%s %s", endpoint, status if status is not None else "-")


class LimitBody:
    """Answers 413 when a request body is too large, without keeping that body.

    The rest of a body that is too large is read and thrown away, up to
    `max_discard` bytes. Answering while the browser is still sending would reset
    the connection, and the page would say "cannot connect" instead of "too large".
    """

    def __init__(self, app, max_body: int, max_discard: int = 200 * 1024 * 1024):
        self.app = app
        self.max_body = max_body
        self.max_discard = max_discard

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        declared = Headers(scope=scope).get("content-length", "")
        too_large = declared.isdigit() and int(declared) > self.max_body
        received, chunks, more = 0, [], True

        while more and received <= self.max_discard:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            more = message.get("more_body", False)
            received += len(chunk)
            if received > self.max_body:
                too_large = True
            if too_large:
                chunks.clear()
            else:
                chunks.append(chunk)

        if too_large:
            return await send_json(send, 413, ErrorCode.FILE_TOO_LARGE, "The request is too large")

        async def replay():
            # First the body that was read above, then whatever comes next (a disconnect)
            if chunks:
                body = b"".join(chunks)
                chunks.clear()
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)
