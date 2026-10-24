# 0049. An IPv6 client is its /64

## Context

ADR 0036 keyed each client's hourly limit by the address in `Fly-Client-IP`, or else by the connection's own, taken whole. An IPv6 host can take any address inside its own /64, so an IPv6 client could rotate addresses and escape the hourly limit. A review of 0e68f0c..HEAD on 2026-10-23 had 25 addresses from one /64 served under the limit of 20. This was reproduced the same day with the fake stages: 25 chats, each from a different address in `2001:db8:1:2::/64`, were all answered 200. The project owner, philipstevens, approved keying IPv6 by its /64 that day, reversing ADR 0036's **The client** for IPv6 and amending §6, with IPv4 still keyed by the address.

## Options

An IPv6 client could be keyed by its /64, the block a host's own addresses come from; by a wider prefix, such as a /56 or /48, which would put clients behind one provider's delegations into one hour; or by the whole address, as before. An IPv4 address written inside IPv6, as `::ffff:203.0.113.1`, could be keyed like any IPv6 address or as the IPv4 address it holds. A value that is no address could be refused or keyed as written.

## Decision

**The key.** `client` parses the address it reads. An IPv6 address keys on its /64, `CLIENT_PREFIX`, written as the network, such as `2001:db8:1:2::/64`. An IPv4 address keys on itself. So does an IPv4 address mapped into IPv6, since every mapped address lies in `::/64`, and keying it there would give every IPv4 client one shared hour. A value that is not an address, such as the test client's peer, keys on itself as written, as every value did before. Both routes key this way, a chat's limit and a comparison's alike.

**Measured.** Against this change, the same 25 chats from one /64 were answered 200 twenty times and `429` `rate_limited` five times. `test_an_ipv6_client_is_its_whole_64_and_an_ipv4_client_its_own_address` has three addresses of one /64 share its two chats an hour, while the next /64 has its own, and has an IPv4 address and its mapped form count as one client. Against the code before this change, the third address in the /64 was served.

## Consequences

A client delegated more than one /64, as a /56 or a /48 gives a site, has an hour for each /64 it holds. Clients that share a /64, as on one LAN, share an hour, as clients behind one IPv4 address already do. ADR 0036's open question stands: whether Fly's proxy replaces a `Fly-Client-IP` a client sends is unverified, and a client that sends a new value each time may escape this limit until the deployment checks it, though never the daily cap. This part came to 59 changed lines, under CLAUDE.md's limit of about 400: 21 in code, 15 in tests, 2 in §6 and 21 in this ADR and the note in ADR 0036.
