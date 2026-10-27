"""ASGI middleware refusing a request before any stage runs: an origin not listed, a long body.

CORS alone only keeps a response from the page that asked, and answers a preflight it refuses with
text of its own, so an origin that is not listed is refused here, ahead of CORS, with the service's
envelope. A body is read only as far as its bound.
"""

import re
from collections.abc import Callable, Collection

from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

LENGTH = re.compile(r"[0-9]+")
# Sent with a refusal that leaves the request's body unread, so the server reads none of the rest.
CLOSE = {"Connection": "close"}


class ListedOrigins:
    """Answers a request whose Origin is not one of `origins` with `refused()`, and runs nothing.

    A request with no Origin is not a browser's cross-origin request, so it is let through.
    """

    def __init__(self, app: ASGIApp, origins: Collection[str], refused: Callable[[], Response]):
        self.app, self.origins, self.refused = app, frozenset(origins), refused

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        origin = Headers(scope=scope).get("origin") if scope["type"] == "http" else None
        if origin is None or origin in self.origins:
            await self.app(scope, receive, send)
        else:
            await self.refused()(scope, receive, send)


class BoundedBody:
    """Passes on at most `limit` bytes of a request's body, and refuses a longer one with 413.

    A longer declared length is refused before any of the body is read, and a body sent without a
    length once what has arrived passes the bound, raised where the route reads it. Any answer that
    starts before the body has been read to its end closes the connection, as the refusal does.
    """

    def __init__(self, app: ASGIApp, limit: int):
        self.app, self.limit = app, limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        declared = headers.get("content-length", "")
        received = 0
        # A body is unread until a message ends it, unless the request declares none.
        unread = bool(LENGTH.fullmatch(declared)) and int(declared) > 0
        unread = unread or "transfer-encoding" in headers

        async def bounded() -> Message:
            nonlocal received, unread
            if LENGTH.fullmatch(declared) and int(declared) > self.limit:
                raise self._refusal()
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.limit:
                raise self._refusal()
            unread = unread and message.get("more_body", False)
            return message

        async def closing(message: Message) -> None:
            if message["type"] == "http.response.start" and unread:
                answered = message.get("headers", [])
                if not any(name.lower() == b"connection" for name, _ in answered):
                    message = {**message, "headers": [*answered, (b"connection", b"close")]}
            await send(message)

        await self.app(scope, bounded, closing)

    def _refusal(self) -> HTTPException:
        """The 413 a body past the bound is answered with, closing the connection.

        Left open, the server would go on reading the rest of the body to discard it, for as long
        as a client kept sending.
        """
        message = f"the request body is longer than {self.limit:,} bytes"
        return HTTPException(413, message, headers=CLOSE)
