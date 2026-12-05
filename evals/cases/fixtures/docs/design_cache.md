# Design: response cache for the pricing service

## Problem
The pricing service recomputes quotes on every request; p95 latency is 900 ms and the
database is the bottleneck during the morning peak.

## Proposal
Add a read-through cache keyed by (customer tier, product id, currency). Entries expire
after 10 minutes (TTL). Price changes publish an invalidation event that deletes the
affected keys immediately.

## Risks
Stale prices if an invalidation event is lost. Mitigation: the short TTL bounds staleness
and a nightly job compares cached and computed prices.

## Rollout
Enable behind a feature flag for 5% of traffic, then 50%, then 100% over two weeks.
