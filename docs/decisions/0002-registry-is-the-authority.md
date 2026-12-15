# Decision 0002: the hive registry is the authority; the memory service is an index

Accepted, 2026-12-15.

**Context.** The white paper wants versioned artifacts with tenant isolation,
server-assigned validation status, revocation and binary payloads, and wants semantic
memory to "index meaning and provenance". A general semantic memory service is built
for recall, not for enforcing who may promote or revoke an artifact.

**Decision.** Raven keeps its own registry (SQLite metadata, content-addressed payload
files) and enforces access, status transitions, integrity and revocation there. Each
artifact version and status change is mirrored to the memory service as a new version
of that concept's record, so the service holds the concept's meaning and history.
Embedding vectors and payload bytes are never sent to it.

**Consequences.** The hive works with the memory service down (the response says the
index was not updated). Isolation does not depend on the memory service's own access
model. The cost is two stores that can disagree; the registry wins, and re-indexing is
idempotent.
