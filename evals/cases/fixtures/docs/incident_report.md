# Incident 2026-02-27: checkout outage

Duration: 42 minutes (09:12-09:54 UTC). Impact: customers could not complete checkout;
about 1,800 orders failed.

Root cause: a database migration added an index without the CONCURRENTLY option, which
locked the orders table.

Detection: alerts on checkout error rate fired after 4 minutes.

Resolution: the migration was cancelled and the lock released. Follow-up actions:
run migrations through the reviewed pipeline only, add a lint rule that rejects
non-concurrent index creation, and add a runbook for table locks.
