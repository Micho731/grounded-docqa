# Larkspur Fleet API Reference (v2)

*Fictional demo document. Larkspur Fleetworks is an invented company used to test document Q&A.*

Base URL: `https://api.larkspur.example/v2`

## Authentication

Every request needs an `Authorization: Bearer <token>` header. Tokens are created in the Fleet Console under Settings > API tokens and expire after 90 days. Tokens can be scoped as `read` or `write`.

## Rate limits

Each token may make 120 requests per minute. Exceeding the limit returns HTTP 429 with a `Retry-After` header giving the number of seconds to wait.

## Endpoints

| Method | Path | Scope | Description |
| --- | --- | --- | --- |
| GET | `/robots` | read | List robots with status and battery level |
| GET | `/robots/{id}` | read | Details for one robot |
| POST | `/robots/{id}/missions` | write | Send a mission (pickup and drop-off stations) |
| POST | `/robots/{id}/pause` | write | Pause a robot at its current position (since firmware 2.2.0) |
| GET | `/missions/{id}` | read | Mission status: queued, active, done or failed |

## Errors

| HTTP code | Meaning |
| --- | --- |
| 400 | Invalid request body |
| 401 | Missing or expired token |
| 403 | Token lacks the required scope |
| 404 | Robot or mission not found |
| 429 | Rate limit exceeded |

## Webhooks

The API can send webhooks for mission events (`mission.done`, `mission.failed`). Webhook payloads are signed with HMAC-SHA256; the signature is in the `X-Larkspur-Signature` header.
