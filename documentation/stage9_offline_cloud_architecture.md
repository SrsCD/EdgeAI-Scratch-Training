# Stage 9 architecture

## Detection and local persistence

The hybrid and scratch webcam loops draw every model prediction immediately. `ConfirmationTracker` associates boxes by class and intersection over union. It emits once after two or more sightings spanning at least eight source seconds, with a configurable 1.5 second missing-frame tolerance. A substantial overlapping class change resets the old track. Webcam timestamps use `perf_counter`; recorded video timestamps come from the source decoder. The existing per-class/source SQLite cooldown remains a second duplicate guard. A sustained detection is an automatic observation, **not** a human-verified decision.

Stage 5H's `detection_events` table and its rows remain intact. Schema version 2 adds `event_state`, `review_history`, `admin_audit`, and `platform_settings`, backfilling state for old rows. The legacy `sync_status` column is retained for compatibility; `event_state.sync_status` is authoritative. The database uses WAL, a busy timeout, transactions, and indexes. New events are inserted into both tables in one transaction. Soft deletion sets a tombstone in `event_state`; the event row and audit record remain. Local UUIDs never change.

## Cloud path

`SyncWorker` runs in its own thread with a separate SQLite connection in the detector and local dashboard. It sends at most 100 outbox records per exchange to the HTTPS Supabase Edge Function and polls for cloud changes. A failed exchange keeps records on disk, marks them failed, and schedules bounded exponential retry (up to 300 seconds). A restart reopens the same outbox. `Sync now` wakes the worker. Connectivity means the result of the last real exchange with the configured endpoint; no arbitrary ping is used.

The Edge Function authenticates a device-specific bearer token by SHA-256 hash through a service-only PostgreSQL function. Only the server-side function uses a Supabase secret key. UUID insert-on-conflict and stable review IDs make timeouts safe to retry. PostgreSQL reviews use optimistic `review_version` checks. Concurrent local and cloud changes become an explicit `conflict` state; neither decision is silently overwritten. Cloud deletions flow back as tombstones. PostgreSQL `admin_audit` records destructive actions.

Cloud dashboard users sign in with Supabase Auth. RLS grants read access only to assigned viewer, reviewer, or admin roles. Review and clear RPCs check roles server side. The browser contains only the publishable key. The local dashboard binds to `127.0.0.1`; mutation requests require a custom local header, and clear/settings actions require the process's admin token printed at launch.

## Tables

| Local SQLite | Cloud PostgreSQL | Purpose |
| --- | --- | --- |
| `detection_events` | `events` | Detection, box, UTC time, confidence, provenance, stable UUID |
| `event_state` | columns in `events` | Device, confirmation, review, sync, acknowledgement, tombstone, versions |
| `review_history` | `review_history` | Immutable manual decisions |
| `admin_audit` | `admin_audit` | Minimal clear-log audit |
| `platform_settings` | `devices` | Device configuration and last sync |

## Current limits

Cloud deployment and live end-to-end verification require a Supabase project, a device token, dashboard user roles, and a static HTTPS host. Local integration tests simulate cloud exchange, so they establish local retry and state behavior only. The tracker uses box overlap rather than a re-identification model; fast movement, long inference gaps, and occlusion can reset confirmation. The persisted cooldown remains per class/source, so simultaneous same-class objects can share a cooldown. Local device ID can change before the first cloud acknowledgement, then becomes immutable. Cloud review conflicts require an operator to accept the cloud decision or rebase and retry the local decision; there is no automatic merge. Evidence images stay local and are not uploaded. The local API loads visible events into browser memory, which is suitable for a single edge device, not an unbounded archive.
