# 0072. The host moved to Lightsail

## Context

ADR 0064 deployed the service on Fly.io, on a free trial whose Machines stop five minutes after they start, until a card ends it. Fly refused both of the project owner's cards, and its billing page, read on 2026-11-28, refuses any prepaid card as a saved payment method. That day the project owner, philipstevens, ruled Fly out, asking for a host that stays on, costs as little as possible and takes the service as it is. The constraints: the database stays on Neon in AWS us-east-1, and `docs/DESIGN.md` §4 places the host beside it. The image runs the API and the Collector together. The hourly limits key a client by the address Fly's proxy names in `Fly-Client-IP`, which that proxy replaces when a client sends one (ADR 0064), or else by the connection's peer. A request carrying that header starts the warm-up after a quiet spell (ADR 0071). §1 caps the budget at $30 a month.

## Options

Read on 2026-11-28 from each provider's own pages:

- **AWS Lightsail.** A Linux instance at $7 a month: 2 vCPUs at a 10% baseline each, 1 GB, 40 GB of disk, 2 TB of transfer and a static IPv4 address. AWS lists prepaid and debit Visa and Mastercard cards among the payment methods AWS Canada accepts. The owner looks after the instance, and HTTPS needs a proxy on it.
- **DigitalOcean.** A 1 GiB Droplet at $6 a month. It refuses prepaid cards and sends their holders to PayPal.
- **Google Cloud and Oracle.** Their free tiers refuse prepaid cards.
- **Hugging Face Spaces.** A Docker Space needs the $9-a-month PRO plan, and its default, free hardware sleeps after 48 hours without a visitor. Hardware that never sleeps adds $0.03 an hour, $22 a month, past the $30 ceiling with PRO. Hugging Face's staff ask for a card that is not prepaid and supports 3-D Secure.
- **Runpod.** It takes a prepaid card in deposits of at least $100 and lists no CPU price in its docs. At a zero balance it stops every Pod, and deletes one that has no network volume.

On a Linux instance:

- **Proxy placement.** Caddy can run on the host or in a container beside the service.
- **Client address header.** The header could stay `Fly-Client-IP`, set by Caddy, which changes no code but names a host the service no longer runs on. It could be `X-Forwarded-For`, a list whose handling of a value the client sent rests on Caddy's defaults. Or it could be `X-Real-IP`, one address that Caddy sets itself.
- **Building the image.** It could be built on the laptop and copied over SSH, about 923 MB a deploy (ADR 0064). Or it could be built by the host's own Docker over SSH, so that only the build context leaves the laptop.

## Decision

**The host.** Lightsail, on the $7 Linux plan with a static IP, as the owner chose on 2026-11-28.

- AWS lists the owner's kind of card as accepted.
- It costs $0.30 a month more than Fly's $6.70 for an always-on 1 GB Machine in `iad`, by Fly's pricing page that day.
- Its CPU baseline, 10% of each of two vCPUs, exceeds the 6.25% of one that §4 records for Fly's `shared-cpu-1x`.

**The Region.** us-east-2, Ohio, the only Region the owner's AWS account offers, as the owner reported on 2026-11-29. The host is therefore one Region from Neon's us-east-1 rather than beside it. From the instance that day, 20 TCP connects to Neon's endpoint took 12.5 to 17.3 ms, median 13.4. From the container, 20 `select 1` on an open connection took 12.2 to 24.8 ms, median 12.3. §4 records 3.4 to 4.0 ms from Ashburn, and every statement a turn sends to the database pays the difference.

**HTTPS and the client's address.**

- `ops/Caddyfile` has Caddy, on the host, terminate TLS for `api.baseweight.co` with a certificate it obtains and renews itself, and proxy to the service on `127.0.0.1:8080`. That is the only address the container publishes on.
- Caddy runs on the host rather than in a container, so the address it reads is the connection's own, with no port publishing between them.
- Caddy sets `X-Real-IP` to that address, replacing any a client sent. `CLIENT_HEADER` reads it, and the client is keyed as before: an IPv4 address by itself, an IPv6 one by its /64.
- A request that never passed Caddy can come only from the host itself, like the deploy's health check. It carries no `X-Real-IP`, so it keys on its peer and starts no warm-up, as Fly's own checks did.

**The host's setup.** `ops/setup_host.sh user@host` is safe to run again.

- It installs Docker and Caddy from their own apt repositories, after checking each key's fingerprint. Docker's, `9DC8…CD88`, is the one Docker's install guide prints. Caddy's guide prints none, so Caddy's, `6576…EA34`, is the one its repository's key carried on 2026-11-29.
- It adds a 2 GB swapfile, puts the SSH user in the `docker` group, and has Caddy serve `ops/Caddyfile` only once `caddy validate` accepts it.
- A package already installed keeps its version, so a second run upgrades nothing.

Ubuntu's own security updates were already set to install unattended.

**Deploys.** `ops/deploy.sh user@host` builds the image with the host's Docker over SSH, with `GIT_SHA` read as before. It replaces the container, which runs with `--restart unless-stopped`, asks health on loopback until it answers, and prunes the unused images. The old container keeps answering while the build runs; the replacement is a restart, as a deploy to Fly's single Machine was. `fly.toml` is deleted, and its three settings, with its note on `CORS_ORIGINS`, move into the script.

**The secrets.**

- The nine values Fly held as secrets live in `/etc/baseweight/service.env`, in a directory and a file only root can read.
- `ops/push_secrets.sh user@host` writes them from `.env`, as uv parses it, over SSH's standard input, never an argument. The host replaces its file only once the new one names all nine.
- `DATABASE_URL` is `NEON_DATABASE_URL`'s direct endpoint, signed in as `app` with `APP_DB_PASSWORD`, as on Fly. A pooled endpoint is refused.
- The values are unquoted, since Docker takes an env file's values as written. A rotated key is a run of the script and a deploy.

**Tests.** Written first. The three limit tests, two for chats and one for comparisons, send `X-Real-IP`, and the wake test reads `CLIENT_HEADER`; against the committed code the three limit tests failed and the wake test passed. With the change all four passed, and so did `make test`, 869 of them. Lint passed.

**Checked.**

- `caddy validate` from Caddy 2.11.9 accepted the Caddyfile, and `caddy fmt` changed nothing in it.
- ShellCheck 0.11.0 found nothing in the three scripts or in the parts of them that run on the host, once two notes were set aside with their reasons. Both are on the secrets script's command, which is spliced on purpose.
- Against a fake env file, the secrets script built `DATABASE_URL` as `app` with the password percent-encoded. It refused a pooled endpoint and a missing key, naming only the variable.

**Deployed.** On 2026-11-29, from commit `2f0b02e` with this ADR's changes uncommitted, so that health reports `2f0b02e0d25fd1d5823d110cc6a59595dc10042d-dirty`.

- **Setup.** `ops/setup_host.sh` ran in 34 s, installing Docker 29.10.1, containerd 2.4.2, buildx 0.39.1 and Caddy 2.11.9. Run again, it took 11 s and left one swap line in `/etc/fstab`. Caddy obtained a Let's Encrypt certificate for `api.baseweight.co`.
- **Secrets.** `ops/push_secrets.sh` ran twice. It left the directory at mode 700 and the file at 600, both root's, holding the nine names.
- **Deploy.** `ops/deploy.sh` took 1 min 26 s, building on the host. The service listened 11.4 s after its container started.
- **Reachability.** From the laptop, health over HTTPS answered 200 in 0.34 s, with the index version and both counts. On the host only `127.0.0.1` holds port 8080, and a request to it from outside got no answer.
- **A chat.** The first committed question answered 200 in 3.21 s end to end, `latency_ms` 2,857, with one supported citation, reporting $0.00137408.
- **Forged addresses.** 19 chats past the term cap, each naming a different `X-Real-IP`, were answered `400` `invalid_request`. A 21st, naming another, was answered `429` `rate_limited` with `Retry-After: 3579`. The laptop's own address, which Caddy put in the header, keyed all 20.
- **Memory.** After them the container's memory had peaked at 338 MiB. The host had 426 MiB available, with 50 MiB of its swap in use.
- **Logs and traces.** The Collector logged no error. The chat's trace, which the base rate keeps, reached Langfuse Cloud with its 11 observations, though a first read returned none.
- **Clean release.** Redeployed the same day from commit `53cdcc0` with no uncommitted change. `ops/deploy.sh` took 25 s, reusing the host's build cache, and the service listened 7.4 s after its container started; health reported `53cdcc090c82a31ef727aa55906601c18df970ed`.

**What was read.** ADRs 0036, 0049, 0064 and 0071 in full; §1, §4, §6, §8.6, §8.7 and §9; and on 2026-11-29 Docker's and Caddy's install guides. The other ADRs were searched for "Fly". Beyond those four, only ADR 0065 put a setting, `CORS_ORIGINS`, in `fly.toml`, and it now lives in the script; the rest record costs and measurements taken on Fly.

**Size.** The first part came to 185 changed lines, under CLAUDE.md's limit of about 400: 15 in `app/api.py`, 14 in tests, 50 in `ops/Caddyfile` and `ops/deploy.sh`, 29 removed with `fly.toml`, and 77 in this ADR. The second came to 201: 133 in `ops/setup_host.sh` and `ops/push_secrets.sh`, 2 in `docs/DESIGN.md`, 2 in `tests/contract/fakes.py` and 64 in this ADR. The owner's amendments to §4 and §8.7 then came to 12: 6 in `docs/DESIGN.md` and 6 in this ADR. The last part, the clean release's record and `HANDOFF.md` read again, came to 205: 195 in `HANDOFF.md` and 10 in this ADR.

## Consequences

**The design document.** The owner amended §6 to name `X-Real-IP` and the proxy in front. On 2026-11-29 the owner also amended §4's host and database rows, with the round trips measured here, and §8.7, whose measured run now runs in the host's region, cross-Region hop included, rather than beside the database.

**The site and the handoff.**

- On 2026-11-29 the site, in its own repository, was changed to call `https://api.baseweight.co`, with both CSP rules naming it: in `connect-src`, and on `/retrieval` in `img-src` too. The owner allowed that edit from this repository's session, once.
- Its end-to-end suite passed, 228 tests, and it was deployed to production from its working tree. From the live `/retrieval` page in Firefox, a comparison answered `200` and the page showed the deployed commit. The change awaits the owner's commit there.
- `HANDOFF.md` was read again on this host from `53cdcc0`. The site's `docs/INTEGRATION-BRIEF.md`, which is filled from it, still holds Fly's values.

**Running costs and upkeep.**

- AWS charges the card monthly, and its page warns that a failed payment can suspend the account.
- Security updates on the instance are the owner's to keep. Ubuntu's install unattended, while Docker's and Caddy's come with `apt upgrade`.

**What staying on changes.**

- The in-process counts now begin again only at a deploy or a restart.
- §8.6's p95 of whole turns can be measured on a host that stays running.
- §8.7's measured run now runs in us-east-2, as the owner set on 2026-11-29, so its turns pay the cross-Region hop a deployed turn pays. Its machine must have two dedicated vCPUs, as many as this host has.
- Neon still scales to zero after five idle minutes, and ADR 0071's warm-up still answers the first request through Caddy after one.
