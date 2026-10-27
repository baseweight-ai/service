"""CORS only hides a response from the page that asked, so an unlisted origin is refused here."""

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
    """A request with no Origin is no browser's cross-origin request, so it passes."""

    def __init__(self, app: ASGIApp, origins: Collection[str], refused: Callable[[], Response]):
        self.app, self.origins, self.refused = app, frozenset(origins), refused

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        origin = Headers(scope=scope).get("origin") if scope["type"] == "http" else None
        if origin is None or origin in self.origins:
            await self.app(scope, receive, send)
        else:
            await self.refused()(scope, receive, send)


class BoundedBody:
    """Refuse a body past `limit` bytes with 413, raised where the route reads it.

    An answer that starts while the body is unread closes the connection, as the refusal does.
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
        """Closes the connection, else the server would read and discard the rest of the body."""
        message = f"the request body is longer than {self.limit:,} bytes"
        return HTTPException(413, message, headers=CLOSE)
