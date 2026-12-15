# Decision 0003: one package, one hive service

Accepted, 2026-12-15.

The white paper sketches separate `packages/`, `adapters/` and `services/` trees and
three services (hive, registry, validation). Stages 0 to 4 use one installable package,
`raven`, and one deployable hive process that contains the registry; the validator is a
client of it. The paper itself asks for "one deployable hive service over premature
microservices". Splitting is deferred until a second consumer needs it.
