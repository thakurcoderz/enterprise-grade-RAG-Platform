# Frontend Build Guide — Enterprise RAG Platform

This document is a complete, self-contained brief for building an **end-to-end frontend**
for this backend. It assumes the reader (human or AI coding agent) has **no prior knowledge**
of the backend. Everything needed — endpoints, schemas, auth, RBAC, error handling,
recommended architecture, and screen-to-endpoint mapping — is here.

> The backend is a citation-grounded Retrieval-Augmented Generation (RAG) API. Users ask
> natural-language questions and get answers that are **only** drawn from documents in their
> tenant's corpus, with citations. There is no general-knowledge chat — if the corpus lacks
> evidence, the API deliberately declines (anti-hallucination). The frontend must surface
> citations, confidence, and "insufficient evidence" states honestly.

---

## 1. Target product

A **single Next.js app with role-based views** (the chosen model):

- **All authenticated users** get the **Ask** experience: a chat/search box, grounded answers
  with inline citations, confidence indicator, and graceful "insufficient evidence" fallback.
- **Editors** additionally get **Ingest** views: upload files, submit URLs, or paste text,
  with controls for `access_policy` and `trust_score`.
- **Admins** additionally get an **Admin / Diagnostics** view to debug why a query returns
  nothing (distinguish "not indexed" from "access-filtered").

Role gating is derived from the logged-in user's **token claims** (see §4).

### Recommended stack & architecture

- **Next.js (App Router) + TypeScript + React Server Components.**
- **BFF (backend-for-frontend) pattern:** the browser never calls the Python API directly
  and never sees the raw token. Instead:
  - Next.js **Route Handlers** (`app/api/**`) or **Server Actions** proxy to the Python API.
  - The bearer token is stored in an **httpOnly, Secure, SameSite=Lax cookie** set by the
    server after login. This avoids XSS token theft and avoids CORS entirely (browser →
    Next.js same-origin; Next.js server → Python API server-to-server).
  - If you instead call the Python API directly from the browser, you MUST configure CORS
    (see §5) and store the token carefully (httpOnly cookie via a tiny proxy is still safer
    than `localStorage`).
- **Styling:** Tailwind CSS + a component library (shadcn/ui recommended).
- **Data fetching:** React Query / SWR for client components; `fetch` in server components.
- **State:** the only global state is "current user/principal" (decoded from the token) and
  the active query/conversation.

```
Browser (Next.js client)
   │  same-origin fetch, cookie-based session
   ▼
Next.js server (Route Handlers / Server Actions)   ← stores token in httpOnly cookie
   │  Authorization: Bearer <token>  (server-to-server)
   ▼
Python RAG API  (this backend)
```

---

## 2. Base URL & environment

| Var | Example | Notes |
|---|---|---|
| `RAG_API_BASE_URL` | `http://localhost:8000` | Python API base. Server-side only (never expose to browser in BFF mode). |
| `SESSION_COOKIE_NAME` | `rag_session` | httpOnly cookie holding the bearer token. |

Interactive API docs for manual exploration: `GET /docs` (Swagger UI), `GET /openapi.json`.

Every response includes an **`x-trace-id`** header — capture it in the UI (e.g. show on error
toasts) for support/log correlation. The same id also appears as `trace_id` in query responses.

---

## 3. Conventions

- All request and response bodies are **JSON**, except `POST /ingest/file` which is
  **`multipart/form-data`**.
- **Auth:** send `Authorization: Bearer <token>` on every protected route (all except
  `/health`, `/ready`, `/metrics`, `/auth/dev-token`).
- **Error shape** (FastAPI standard):
  ```json
  { "detail": "human-readable message" }
  ```
  For `422 Unprocessable Entity` (validation), `detail` is an **array** of field errors:
  ```json
  { "detail": [ { "loc": ["body","query"], "msg": "Field required", "type": "missing" } ] }
  ```
- **Status codes you must handle:**
  | Code | Meaning | UI handling |
  |---|---|---|
  | 200 | OK | — |
  | 400 | Bad request (e.g. SSRF-blocked URL) | Show `detail`. |
  | 401 | Missing/invalid/expired token | Redirect to login / refresh token. `WWW-Authenticate: Bearer` header present. |
  | 403 | Forbidden (need editor/admin, or dev-token disabled) | Show "insufficient permissions". |
  | 422 | Validation error | Map `detail[].loc` to form fields. |
  | 500 | Server misconfig (e.g. no token secret) | Generic error + trace id. |
  | 503 | Pipeline unavailable (startup/health) | "Service warming up", retry. |

---

## 4. Authentication & RBAC (read carefully — this is the #1 source of confusion)

### Token
A signed **bearer token** (JWT-like, HMAC-signed). It encodes a **principal**:

```ts
interface Principal {
  subject: string;     // who (free-form id, e.g. email)
  tenant_id: string;   // data isolation boundary
  roles: string[];     // access-group roles (e.g. ["editor","eng"])
  is_admin: boolean;   // bypasses document-level access filtering
}
```

The backend derives `tenant_id` and `roles` **from the token, never from the request body**.
A user can only ever read/write their own tenant's data.

### Two different "role" concepts — do NOT conflate them
| Thing | Lives on | Controls |
|---|---|---|
| **`editor` role** | the **token** | Permission to **set** `access_policy` / non-default `trust_score` when *ingesting*. |
| **`access_policy`** | a **document** | Which roles may later **retrieve** that document. Empty = public within the tenant. |
| **`admin` (`is_admin`)** | the **token** | Bypasses document-level access filtering (sees everything in the tenant). |

> **Critical pitfall to design around:** ingesting a document with `access_policy: ["eng"]`
> while your *query* token only has role `editor` means **you cannot read your own document** —
> `editor` lets you *set* the policy, but you must also carry the `eng` role (or be admin) to
> *read* it. The Ingest UI should make this obvious: when a user adds an access group, warn
> "only tokens with one of these roles (or admins) will be able to retrieve this document."
> Leaving `access_policy` empty makes the document public within the tenant.

### Login flow (dev/demo — no IdP yet)
There is no production identity provider wired yet. For dev/demo, the backend exposes a
**token-minting endpoint** that must be explicitly enabled (`RAG_SECURITY__ALLOW_DEV_TOKEN=true`
on the backend; returns `403` otherwise). Your Next.js "login" page collects a
subject/tenant/roles selection (or a fixed dev user mapping) and calls it:

```
POST /auth/dev-token          (no auth required; gated by backend flag)
```

The Next.js server then stores the returned `access_token` in the httpOnly session cookie.
**When a real IdP is added, only this login step changes** — every other endpoint keeps the
same `Authorization: Bearer` contract, so build the login behind an interface you can swap.

To know the current user's roles in the UI (for gating menus), decode the JWT payload on the
server (base64url of the part before the first `.`) — it contains `sub`, `tenant_id`, `roles`,
`is_admin`, `exp`. Do not trust client-side decoding for security decisions; the backend
enforces everything. Client-side decoding is only for showing/hiding UI affordances.

---

## 5. CORS (only relevant if the browser calls the Python API directly)

If you use the BFF pattern (recommended), CORS is irrelevant. If the browser calls the Python
API directly, the backend must be configured with your origin:

```
RAG_CORS__ALLOW_ORIGINS=["http://localhost:3000"]
```

Empty by default (no cross-origin access). With credentials, do not use `*`.

---

## 6. Endpoint reference

Legend — **Auth:** `none` | `user` (any valid token) | `editor` (conditionally) | `admin`.

### 6.1 `GET /health` — liveness · Auth: none
Response `200`:
```ts
interface HealthResponse { status: string; version: string; env: string }
```

### 6.2 `GET /ready` — readiness · Auth: none
Response `200`:
```ts
interface ReadyResponse { ready: boolean; checks: Record<string, unknown> }
```
Use to gate a "service warming up" splash. May return `200` with `ready:false` during startup.

### 6.3 `GET /metrics` — Prometheus metrics · Auth: none
Returns plain-text Prometheus exposition. Not for UI consumption (ops only).

### 6.4 `POST /auth/dev-token` — mint a dev token · Auth: none (backend-flag-gated)
Request:
```ts
interface DevTokenRequest {
  subject?: string;     // default "dev-user", e.g. "alice@example.com"
  tenant_id?: string;   // default "default", e.g. "demo"
  roles?: string[];     // default []; e.g. ["editor","eng"]
  is_admin?: boolean;   // default false
}
```
Response `200`:
```ts
interface TokenResponse { access_token: string; token_type: "bearer"; expires_in: number }
```
Errors: `403` if `RAG_SECURITY__ALLOW_DEV_TOKEN` is false; `500` if no token secret configured.

### 6.5 `POST /query` — ask a question · Auth: user
Request:
```ts
interface QueryRequest { query: string }   // min length 1
```
Response `200`:
```ts
interface QueryResponse {
  query: string;
  answer: string;                 // grounded answer, OR the insufficient-evidence message
  citations: Citation[];          // empty on fallback
  is_fallback: boolean;           // true = system declined (no/weak evidence)
  confidence: ConfidenceScore | null;  // null when nothing was retrieved
  suggestions: string[];          // shown on fallback (how to refine the query)
  trace_id: string | null;
}
```
**UI rules:**
- If `is_fallback` is `true`: render the `answer` as a neutral "I couldn't find enough
  evidence" state, list `suggestions`, and **do not** show a confident answer styling.
- An empty result is intentionally ambiguous: it may mean *nothing indexed* OR *documents
  exist but your roles can't read them*. Do not claim "no such document exists." (Admins can
  disambiguate via §6.9.)
- If `is_fallback` is `false`: render `answer` with inline citation markers (`[C1]`, `[C2]`,
  …) linked to the matching `citations[]` entries. Show `confidence.value` (0–1) as a badge.

### 6.6 `POST /ingest` — index already-extracted text · Auth: user (editor to set policy/trust)
Request:
```ts
interface InlineDocument {
  text: string;                 // required
  source_uri: string;           // required; shown in citations (URL/path/stable id)
  title?: string | null;
  author?: string | null;
  source?: SourceType;          // default "plaintext"
  trust_score?: number;         // 0..1, default 0.5  (non-default requires editor)
  access_policy?: string[];     // default []; non-empty requires editor (see §4)
}
interface IngestRequest { documents: InlineDocument[] }  // min 1
```
Response `200`: `IngestResponse` (see §7). Error `403` if a non-editor sets `access_policy`
or a non-default `trust_score`.

### 6.7 `POST /ingest/file` — upload & extract files · Auth: user (editor to set policy/trust)
**`multipart/form-data`** with fields:
| Field | Type | Notes |
|---|---|---|
| `files` | file (repeatable) | One or more docs: PDF/DOCX/PPTX/XLSX/HTML/MD/TXT/… Server extracts text via markitdown. |
| `trust_score` | number | default 0.5; non-default requires editor. |
| `access_policy` | string (repeatable) | Repeat the field for multiple groups; non-empty requires editor. |

Response `200`: `IngestResponse`. This is the **preferred** ingestion path for real documents
(deterministic server-side extraction, no SSRF surface).

Example (browser `FormData`):
```ts
const fd = new FormData();
for (const f of fileList) fd.append("files", f);
fd.append("trust_score", "0.7");
fd.append("access_policy", "eng");      // repeat for more groups
await fetch("/api/ingest/file", { method: "POST", body: fd });  // BFF route adds auth
```

### 6.8 `POST /ingest/url` — fetch, extract & index a URL · Auth: user (editor to set policy/trust)
Request:
```ts
interface UrlIngestRequest {
  urls: string[];               // min 1; PUBLIC http(s) only
  trust_score?: number;         // default 0.5
  access_policy?: string[];     // default []
}
```
Response `200`: `IngestResponse`. **SSRF-guarded:** private/loopback/link-local/metadata hosts
are rejected with `400` (`detail` explains which host). Surface that message to the user.

### 6.9 `POST /admin/retrieval-diagnostics` — why did a query return nothing? · Auth: admin
Request:
```ts
interface DiagnoseRequest {
  query: string;
  simulate_roles?: string[] | null;  // null = no access filter (admin view); e.g. ["editor"]
}
```
Response `200`:
```ts
interface DiagnoseResponse {
  query: string;
  tenant_id: string;                 // the admin's own tenant
  simulated_roles: string[] | null;
  total_in_tenant: number;           // chunks matching tenant with NO access filter
  visible: number;                   // chunks the simulated roles can actually see
  blocked: number;                   // total_in_tenant - visible
  blocking_policies: string[];       // access_policy values causing the blocks
  blocked_sources: string[];         // source URIs of blocked docs (admin-only visibility)
}
```
Error `403` for non-admins. Use this to power an admin "Diagnose" panel: if `blocked > 0`,
show "N documents are hidden from role X; add one of [blocking_policies] to see them."

---

## 7. Shared data models (TypeScript)

```ts
type SourceType =
  | "pdf" | "wiki" | "database" | "api" | "cloud_storage" | "web" | "plaintext";

interface Citation {
  chunk_id: string;
  document_id: string;
  source_uri: string | null;   // file path / URL shown to the user; may be null
  label: string;               // the marker text, e.g. "C1" (maps to [C1] in answer)
  quote: string | null;        // supporting excerpt, if available
}

interface ConfidenceScore {        // every field is 0..1
  value: number;                   // overall; compare against the gate (default 0.45)
  freshness: number;
  source_quality: number;
  retriever_agreement: number;
  semantic_alignment: number;
}

interface IngestResponse {
  created: number;          // new docs indexed first time
  new_versions: number;     // re-indexed (content changed)
  unchanged: number;        // skipped, identical content (dedupe)
  batch_duplicates: number; // duplicates within this request
  chunks_written: number;   // total chunks embedded + stored
  errors: string[];         // per-document failures (partial success is possible)
}
```

**Citations ↔ answer linking:** the `answer` text contains markers like `[C1]`, `[C2]`. Match
`Citation.label` (`"C1"`) to the marker. Render each as a clickable chip/footnote showing
`source_uri` and, if present, `quote`. If `source_uri` looks like a path/URL, link or display
it; it is the provenance the backend guarantees.

---

## 8. Suggested screens → endpoints → role

| Screen | Endpoints | Role | Notes |
|---|---|---|---|
| **Login** | `POST /auth/dev-token` | none | Collect subject/tenant/roles (dev). Store token in httpOnly cookie. |
| **Ask** (chat/search) | `POST /query` | user | Core experience. Render answer + citations + confidence; handle `is_fallback`. |
| **Ingest – Upload** | `POST /ingest/file` | user/editor | Drag-drop files; optional access_policy/trust_score (editor-gated UI). |
| **Ingest – URL** | `POST /ingest/url` | user/editor | URL list; show SSRF `400` errors. |
| **Ingest – Paste text** | `POST /ingest` | user/editor | Title/author/source_uri + text. |
| **Admin – Diagnostics** | `POST /admin/retrieval-diagnostics` | admin | Explain empty results; show blocking policies. |
| **Status** (optional) | `GET /health`, `GET /ready` | none | Health badge / warming-up splash. |

**Role gating:** decode the token server-side; expose `roles`/`is_admin` to the layout to
show/hide Ingest (needs `editor` to be useful) and Admin (needs `is_admin`). The backend still
enforces; UI gating is for UX only.

---

## 9. Reference: a minimal typed API client (server-side / BFF)

```ts
// lib/ragClient.ts — runs on the Next.js server; reads token from the session cookie.
const BASE = process.env.RAG_API_BASE_URL!;

async function call<T>(path: string, init: RequestInit, token?: string): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: {
      ...(init.headers ?? {}),
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    cache: "no-store",
  });
  const traceId = res.headers.get("x-trace-id");
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new ApiError(res.status, body.detail ?? res.statusText, traceId);
  }
  return res.json() as Promise<T>;
}

export const rag = {
  devToken: (b: DevTokenRequest) =>
    call<TokenResponse>("/auth/dev-token", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) }),
  query: (b: QueryRequest, token: string) =>
    call<QueryResponse>("/query", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) }, token),
  ingestText: (b: IngestRequest, token: string) =>
    call<IngestResponse>("/ingest", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) }, token),
  ingestUrl: (b: UrlIngestRequest, token: string) =>
    call<IngestResponse>("/ingest/url", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) }, token),
  ingestFile: (fd: FormData, token: string) =>
    call<IngestResponse>("/ingest/file", { method: "POST", body: fd }, token), // no Content-Type; browser sets boundary
  diagnose: (b: DiagnoseRequest, token: string) =>
    call<DiagnoseResponse>("/admin/retrieval-diagnostics", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) }, token),
};

class ApiError extends Error {
  constructor(public status: number, public detail: unknown, public traceId: string | null) {
    super(typeof detail === "string" ? detail : "Request failed");
  }
}
```

---

## 10. Behavioral gotchas the FE must respect

1. **No streaming.** `/query` returns the full answer in one response (no SSE/token stream
   today). Show a loading state; expect end-to-end latency up to a few seconds.
2. **Closed-book by design.** Out-of-corpus questions return `is_fallback: true`. Never
   present that as a model "opinion" — it's a deliberate decline.
3. **Empty ≠ nonexistent.** An empty/fallback result can be access-filtering, not absence.
   Don't tell users "that doesn't exist." Admins use diagnostics (§6.9) to disambiguate.
4. **Eventual consistency on ingest.** Newly ingested documents may take a short time to
   become queryable. After an ingest, consider a brief delay or a "indexing…" hint before the
   doc is reliably retrievable.
5. **Partial ingest success.** `IngestResponse.errors[]` can be non-empty even on `200`;
   surface per-file errors.
6. **`access_policy` is a footgun** (see §4) — guide the user explicitly in the Ingest UI.
7. **Token expiry.** Tokens expire (`expires_in`, default 3600s). On `401`, refresh/re-login.
8. **Tenant isolation.** Everything is scoped to the token's tenant; there is no cross-tenant
   browsing. Don't build UI that implies otherwise.

---

## 11. Quick manual smoke test (before building UI)

```bash
# 0. Backend: enable dev tokens + (if calling API from browser directly) CORS
#    RAG_SECURITY__ALLOW_DEV_TOKEN=true
#    RAG_CORS__ALLOW_ORIGINS=["http://localhost:3000"]

# 1. mint a token
TOKEN=$(curl -s localhost:8000/auth/dev-token -H 'Content-Type: application/json' \
  -d '{"subject":"me","tenant_id":"demo","roles":["editor","eng"]}' | jq -r .access_token)

# 2. ingest a public doc
curl -s localhost:8000/ingest -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"documents":[{"text":"Checkout times out under load; roll back the release and scale the pool.","source_uri":"runbook://checkout","access_policy":[]}]}'

# 3. ask
curl -s localhost:8000/query -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"query":"what do I do when checkout times out?"}' | jq

# 4. (admin) diagnose
ADMIN=$(curl -s localhost:8000/auth/dev-token -H 'Content-Type: application/json' \
  -d '{"tenant_id":"demo","is_admin":true}' | jq -r .access_token)
curl -s localhost:8000/admin/retrieval-diagnostics -H "Authorization: Bearer $ADMIN" \
  -H 'Content-Type: application/json' -d '{"query":"checkout","simulate_roles":["viewer"]}' | jq
```
