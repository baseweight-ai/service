# 0036. The per-client limit

## Context

`docs/DESIGN.md` §6 lists `max_turns_per_hour` among `/v1/meta`'s limits and §9 asks for per-IP budgets, but no limiter existed, so the field read `null` (ADR 0015). On 2026-10-20 the project owner, philipstevens, chose to build the service's limits in `app/budget.py`, the daily cap first (ADR 0035) and then this: 20 chats per client an hour, with `/v1/compare`'s own limit to follow at 20 times a chat's measured cost over a comparison's. Fly's proxy names the address of the client it took a request from in `Fly-Client-IP`, by its request-headers page (docs.fly.io/networking/request-headers, read 2026-10-20). The page does not say whether the proxy replaces a value of that header that the client sent itself, and says that behind another proxy in front of Fly the header names that proxy rather than the client.

## Options

The client could be keyed by the connection's peer, which on Fly is the proxy, so that every visitor would share one hour; by `Fly-Client-IP`; or by the entry of `X-Forwarded-For` before the app's own address, which the page places last without saying what becomes of a list a client sent. The hour could be a clock hour, which lets a client start 40 chats across its boundary, or any hour, sliding. A refused request could be counted, which lengthens the wait of a client that keeps asking, or not. The day's cap or the client's hour could be checked first. A refused request could be logged as a failure, or not. The counts could live in the process, beside the cap's, or in Postgres, which needs a migration.

## Decision

**The limit.** 20 chats a client in any hour, `CHATS_PER_HOUR`, the project owner's figure. A chat admitted exactly an hour ago has left the hour. A refused chat is not counted, and a client none of whose chats is still in the hour is forgotten. Past the limit, `/v1/chat` answers `429` `rate_limited` with `Retry-After` the whole seconds, rounded up, until the client's earliest chat in the hour leaves it: a delay the service knows, so §6's rule has it sent. The day's cap is checked first, so a chat the spent day refuses uses none of its client's hour. `/v1/meta`'s `max_turns_per_hour` is read from the limiter the route admits by. The counts live in the process, as the cap's do, and a restart begins them again.

**The client.** The address in `Fly-Client-IP`, or without it the connection's peer, which is the client itself wherever nothing proxies the request, as under `make serve`. Fly's page names that header for the client's address, and suggests it may be the better choice than `X-Forwarded-For` where no other proxy stands in front of Fly.

**Logging.** A limit the client reached is answered and not logged, since the API logs only the failures that are not the client's (ADR 0015). The cap's `503` is still logged.

**What is published.** §6 says what `max_turns_per_hour` counts and what the `429` carries. In `openapi.json` the 429's description and its `Retry-After` header's name the client's limit beside the provider's; no field or code changed.

**Size.** 203 changed lines, under CLAUDE.md's limit of about 400: 76 in code, 100 in tests and 27 in this ADR and §6, beside the generated `openapi.json`.

**Superseded in part.** ADR 0049 supersedes **The client** for IPv6. An IPv6 address is keyed by the /64 it lies in, while an IPv4 address, written plainly or mapped into IPv6, is still keyed by itself.

## Consequences

Whether Fly's proxy replaces a `Fly-Client-IP` a client sends is not established, so until the deployment checks it, a client that sends a new address each time may escape this limit, though never the daily cap. The deployment checks it before relying on the limit, by sending requests through the proxy with forged values of the header. A proxy or content network put in front of Fly would make every visitor one client, with 20 chats an hour among them all, so adding one means changing what the client is keyed by. The limit spreads the day among clients and reserves none of it for anyone: at the $0.0015 a chat cost in ADR 0034's smoke run, one client's 20 chats an hour cost $0.03, so one client alone can spend the day's $0.15 in about five hours. `/v1/compare` gets a limit of its own once a comparison's cost is measured. The site backs off on a `429` by its `Retry-After`, which the service's own limit always sends, and `max_turns_per_hour` is no longer `null`. That a restart begins the counts again belongs in `HANDOFF.md` when that is written.
