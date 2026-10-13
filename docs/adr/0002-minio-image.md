# 0002. MinIO image

## Context

`docs/DESIGN.md` §4 puts the local Langfuse v4 on "S3-compatible storage, via compose" without naming an image, and the compose task named the service `minio`. §4 pins images by digest in the compose file, and the compose task asked for the tag each digest resolved from in a comment beside it. On 2026-10-13 neither image MinIO publishes resolved without an account. Docker Hub no longer has `minio/minio`: the Hub API returns 404 for the repository, and the registry refuses an anonymous pull as "repository does not exist or may require authorization". `quay.io/minio/minio` returns 401 for its manifest even with an anonymous pull token, while a public Quay repository checked the same way, `prometheus/busybox`, returns 200.

## Options

Chainguard's build, `cgr.dev/chainguard/minio`, which Langfuse's own v4 `docker-compose.yml` runs: it resolves without an account, but its free registry carries no version tags. Building MinIO from source in this repo: the release is ours to choose, at the cost of a Dockerfile and a Go build on every fresh setup. Another S3-compatible server, such as SeaweedFS, which Langfuse's storage guide lists: it sidesteps MinIO's distribution problem but replaces the component the compose task named.

## Decision

`ops/compose.yaml` runs `cgr.dev/chainguard/minio@sha256:dc455cdd4db6e390b1b26514f15ff37681a777bf8dab41aac445a0259f751e56`, resolved from `latest` on 2026-10-13. In that image `minio --version` reports `RELEASE.2026-09-22T19-25-18Z` under GNU AGPLv3; MinIO runs only in the local stack, away from the public demo, so §4's licence rule asks nothing more. It is the build Langfuse runs, and the only option that needs neither a new file nor a different server. Chainguard's free registry publishes no version tags for this image: of the 2,738 tags it listed on 2026-10-13, all but `latest` and `latest-dev` were signatures or attestations keyed by digest. So the comment beside the pin names `latest`, with the MinIO release for reference, and the digest alone is the pin. Accepted by the project owner, philipstevens, on 2026-10-13.

## Consequences

A refresh can only move forward: resolving `latest` again always yields Chainguard's newest build. Whether Chainguard keeps older digests pullable is unconfirmed; the pinned digest resolved anonymously on 2026-10-13, and no retention policy was checked. If it stops resolving, `make up` fails pulling `minio`. The remedy is to resolve `latest` again (`docker buildx imagetools inspect cgr.dev/chainguard/minio:latest`), replace the digest in `ops/compose.yaml` and the release in its comment (`minio --version` in the new image), and confirm with `make up` and one span through the collector reaching Langfuse. If Chainguard stops publishing the image, a new ADR supersedes this one with one of the other options.
