# Vision Sense

**Real-time AI video analytics for factory and office premises.**
Vision Sense processes 40+ live cameras to detect vehicles and number plates, fire and smoke, and unauthorized entry, then alerts the on-duty in-charge.

> This is a reference design. Performance figures are **targets**, not measured results. The code blocks show the key integration points, not the complete codebase. Benchmark and test before production use.

## Contents
1. [Features](#1-features)
2. [Architecture](#2-architecture)
3. [Tech Stack](#3-tech-stack)
4. [Frame Extraction](#4-frame-extraction)
5. [Inference Performance](#5-inference-performance)
6. [AI/ML Layer](#6-aiml-layer)
7. [GenAI, Embeddings and Fallback](#7-genai-embeddings-and-fallback)
8. [Backend, Data and Alerts](#8-backend-data-and-alerts)
9. [Frontend (Next.js)](#9-frontend-nextjs)
10. [End-to-End Integration](#10-end-to-end-integration)
11. [Docker](#11-docker)
12. [CI/CD with GitHub Actions](#12-cicd-with-github-actions)
13. [Azure Deployment](#13-azure-deployment)
14. [Security and Privacy](#14-security-and-privacy)
15. [Reliability, Monitoring and Testing](#15-reliability-monitoring-and-testing)
16. [Limitations and Licensing](#16-limitations-and-licensing)

---

## 1. Features

| Use case | Detection method | Alert level |
|---|---|---|
| Vehicle entry/exit | Detect, track, locate plate, OCR, match allow-list | Info / High for unknown vehicle |
| Fire and smoke | Custom YOLOv8 model with multi-frame confirmation | Critical |
| Unauthorized entry | Person in a restricted zone outside the allowed schedule | High |
| Camera health | Lost, frozen or blocked stream | Operations |
| Incident search | Natural-language query | Dashboard |

Camera-based fire detection **supplements** certified fire alarm systems. It does not replace them.

---

## 2. Architecture

Video is processed on an on-premises GPU server. Only events, snapshots and short clips go to Azure.

**Why hybrid:** 40 cameras at about 4 Mbps each would need about 160 Mbps of continuous upload. Edge processing reduces bandwidth and latency, and detection continues during internet outages.

```mermaid
flowchart LR
  subgraph Edge["On-premises GPU server"]
    CAM[IP cameras RTSP] --> ING[FFmpeg ingestion]
    CAM --> MTX[MediaMTX WebRTC]
    ING --> INF[YOLOv8 batch inference]
    INF --> TRK[ByteTrack + OCR + rules]
    TRK --> SIREN[Local siren]
    TRK --> OUT[(Offline outbox)]
  end
  subgraph Azure
    HUB[IoT Hub] --> SB[Service Bus]
    SB --> EVT[event-service]
    EVT --> PG[(PostgreSQL + pgvector)]
    EVT --> Q[Service Bus alert and AI queues]
    Q --> ALERT[alert-service]
    Q --> AI[ai-service]
    AI --> AOAI[Azure OpenAI]
    EVT --> WPS[Web PubSub]
    API[api-gateway] --> PG
    WEB[Next.js dashboard]
    ALERT --> MSG[SMS / WhatsApp / Email / Push]
  end
  OUT --> HUB
  OUT -. snapshots .-> BLOB[(Blob Storage)]
  WEB --> API
  WPS --> WEB
  MTX -. live video over LAN/VPN .-> WEB
```

**Design rule:** the LLM is never in the detection or alert path. Alerts use a template; the AI summary is added later.

---

## 3. Tech Stack

| Layer | Technology |
|---|---|
| Video | FFmpeg, OpenCV, MediaMTX |
| ML | YOLOv8, TensorRT, ByteTrack, PaddleOCR |
| Edge | Docker, Azure IoT Edge, NVIDIA Container Toolkit |
| Backend | Node.js (API, events, alerts), Python FastAPI (AI) |
| Frontend | Next.js 16 (App Router), TypeScript, TanStack Query, MSAL |
| Data | PostgreSQL + pgvector, Redis, Blob Storage |
| Messaging | IoT Hub, Service Bus, Web PubSub |
| GenAI | Azure OpenAI GPT-5.2, text-embedding-3-large |
| DevOps | GitHub Actions, ACR, Container Apps, Bicep, Azure Monitor |

```
vision-sense/
  web/                  # Next.js dashboard
  services/{api-gateway,event-service,alert-service,ai-service}/
  edge/{ingestion,inference}/
  ml/{train,eval,export}/
  infra/                # Bicep and IoT Edge manifest
  .github/workflows/
  docker-compose.yml
```

---

## 4. Frame Extraction

Cameras deliver 25–30 FPS, but every frame is not needed.

| Task | Starting sample rate |
|---|---|
| Gate / number plate | 8–10 FPS |
| Intrusion | 5 FPS |
| Fire / smoke | 1–2 FPS |

At an average of 5 FPS, 40 cameras produce **200 frames per second**, compared with 1,000 at 25 FPS.

```python
import subprocess, time
import numpy as np

W, H, FPS = 1280, 720, 5
FRAME_BYTES = W * H * 3

def stream_camera(cam_id: str, url: str, buffer):
    backoff = 1
    while True:
        proc = subprocess.Popen([
            "ffmpeg", "-nostdin", "-loglevel", "error",
            "-rtsp_transport", "tcp", "-timeout", "5000000",   # microseconds, FFmpeg 5+
            "-i", url, "-an",
            "-vf", f"fps={FPS},scale={W}:{H}",
            "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
        ], stdout=subprocess.PIPE)
        try:
            while True:
                raw = proc.stdout.read(FRAME_BYTES)
                if len(raw) < FRAME_BYTES:
                    break
                frame = np.frombuffer(raw, np.uint8).reshape(H, W, 3)
                buffer.put(cam_id, frame, time.time())
                backoff = 1
        finally:
            proc.kill()
            proc.wait()
        time.sleep(backoff)
        backoff = min(backoff * 2, 30)
```

The `fps` filter drops output frames after decoding. If decoding is the bottleneck, use NVDEC (`-hwaccel cuda`) or the camera's low-resolution substream.

---

## 5. Inference Performance

A **latest-frame buffer** keeps one frame per camera, so a slow moment never builds a backlog.

```python
import threading

class LatestFrames:
    def __init__(self):
        self.slots, self.cv = {}, threading.Condition()

    def put(self, cam_id, frame, ts):
        with self.cv:
            self.slots[cam_id] = (frame, ts)
            self.cv.notify()

    def next_batch(self, max_batch=16, max_wait=0.02):
        with self.cv:
            self.cv.wait_for(lambda: self.slots)
            self.cv.wait_for(lambda: len(self.slots) >= max_batch, timeout=max_wait)
            ids = list(self.slots)[:max_batch]
            return [(c, *self.slots.pop(c)) for c in ids]
```

**Micro-batching:** images that arrive together share one GPU forward pass. A batch runs when it is full or after 20 ms.

```python
from ultralytics import YOLO
model = YOLO("vehicle_person.engine")

while True:
    batch = buffer.next_batch()
    results = model.predict([f for _, f, _ in batch], imgsz=640, conf=0.35, verbose=False)
    for (cam_id, frame, ts), res in zip(batch, results):
        handle(cam_id, frame, ts, res)   # per-camera tracker and rules
```

```bash
yolo export model=best.pt format=engine half=True dynamic=True batch=16 imgsz=640
```

Other techniques: model warm-up at startup, TensorRT FP16, OCR only on the best crop of each new vehicle track, and priority for critical cameras.

**Latency target:** event to dashboard alert under 2 s (p95), including a 3-of-5-frame confirmation at 5 FPS. External SMS delivery is not included.

**Capacity:** validate one T4-class GPU against the real load (all models, OCR and decoding). Keep a standby server.

---

## 6. AI/ML Layer

| Model | Base | Classes |
|---|---|---|
| General | YOLOv8s/m pretrained on COCO | person, car, motorcycle, bus, truck |
| Plate | Fine-tuned YOLOv8 | number_plate |
| Fire/smoke | Fine-tuned YOLOv8 | fire, smoke |

COCO has no number plate, fire or smoke class, so these need custom datasets.

**Plate pipeline:** vehicle → track → plate → best-crop scoring → perspective correction → OCR → format validation → character voting across frames → allow-list match.

**Poor-quality images**
- Augment with blur, noise, compression, brightness and perspective changes
- Train on the site's own day, night and rain footage
- Use zone crops or tiled inference for small objects
- Send low-confidence reads to manual review

A model cannot recover detail that was never captured. Camera angle, shutter speed, IR lighting and plate width in pixels matter most.

**Intrusion:** the bottom centre of a person box is inside a restricted polygon, outside the schedule, for N of M frames. Identity verification needs access-control integration.

**Metrics:** precision, recall, mAP50-95, full-plate exact-match accuracy, false alerts per camera per day, and missed-event rate. Split data by camera and date to avoid leakage.

---

## 7. GenAI, Embeddings and Fallback

GPT-5.2 writes incident summaries, turns search text into validated filters (never raw SQL) and produces shift reports. It does **not** detect objects.

| Order | Option | Used when |
|---|---|---|
| 1 | `gpt-5.2` | Normal operation |
| 2 | `gpt-5.4-mini` | Timeout, rate limit or server error |
| 3 | Fixed template | Both models fail |

```python
import os, logging
from openai import OpenAI, APIConnectionError, RateLimitError, InternalServerError

client = OpenAI(
    base_url=os.environ["AZURE_OPENAI_BASE_URL"],   # .../openai/v1/
    api_key=os.environ["AZURE_OPENAI_API_KEY"],     # from Key Vault
    max_retries=1, timeout=8,
)
CHAIN = [os.environ["PRIMARY_DEPLOYMENT"], os.environ["FALLBACK_DEPLOYMENT"]]

def summarize(event: dict) -> str:
    messages = [
        {"role": "system", "content": "Summarize the security event in 2 lines using only the given fields."},
        {"role": "user", "content": str(event)},
    ]
    for deployment in CHAIN:
        try:
            r = client.chat.completions.create(model=deployment, messages=messages)
            if r.choices[0].message.content:
                return r.choices[0].message.content
        except (APIConnectionError, RateLimitError, InternalServerError):
            logging.exception("LLM call failed: %s", deployment)
    return f"{event['type']} at {event['camera']} on {event['time']}"
```

**Model lifecycle:** Azure lists retirement of `gpt-5.2` on **8 June 2027** (checked December 2026). Keep deployment names in configuration and evaluate a replacement before then. See the [retirement schedule](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirement-schedule).

**Embeddings:** `text-embedding-3-large` with `dimensions=1024` over event summaries and metadata, stored in pgvector with an HNSW cosine index. Search applies SQL filters (site, time, camera, type) together with vector similarity. Changing the embedding model requires re-indexing.

---

## 8. Backend, Data and Alerts

| Service | Responsibility |
|---|---|
| api-gateway | Auth, role checks, REST, Web PubSub negotiate |
| event-service | Consume, validate, store, publish |
| alert-service | Roster, notification, escalation |
| ai-service | Summaries, embeddings, search |

| Method | Endpoint |
|---|---|
| GET/POST | `/api/v1/cameras` |
| PUT | `/api/v1/cameras/{id}/zones` |
| GET | `/api/v1/events` |
| POST | `/api/v1/alerts/{id}/ack` |
| POST | `/api/v1/search` |
| GET | `/api/v1/realtime/negotiate` |

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE cameras (
  id UUID PRIMARY KEY, site_id UUID NOT NULL, name TEXT NOT NULL,
  zones JSONB, sample_fps INT DEFAULT 5, status TEXT
);
CREATE TABLE events (
  id UUID PRIMARY KEY, camera_id UUID REFERENCES cameras(id),
  type TEXT NOT NULL, severity TEXT NOT NULL, plate TEXT, confidence REAL,
  model_version TEXT, snapshot_path TEXT, summary TEXT,
  occurred_at TIMESTAMPTZ NOT NULL, embedding VECTOR(1024)
);
CREATE INDEX ON events (camera_id, occurred_at DESC);
CREATE INDEX ON events USING hnsw (embedding vector_cosine_ops);

CREATE TABLE alerts (
  id UUID PRIMARY KEY, event_id UUID REFERENCES events(id),
  dedup_key TEXT UNIQUE, status TEXT, assigned_to UUID,
  acked_at TIMESTAMPTZ, escalation_level INT DEFAULT 0
);
```

**Alert flow:** confirm → deduplicate → assign severity → find the in-charge in the shift roster → notify → wait for acknowledgement → escalate.

| Severity | Channels | Escalation without acknowledgement |
|---|---|---|
| Critical | Siren, call, SMS, WhatsApp, push | 60 s to supervisor, then plant head |
| High | SMS, push | 3 min to supervisor |
| Info | Dashboard | None |

Use idempotency keys, retries with backoff and dead-letter queues. SMS in India requires DLT-registered senders and templates.

---

## 9. Frontend (Next.js)

| Route | Purpose |
|---|---|
| `/live` | Camera grid over WebRTC |
| `/alerts` | Real-time feed and acknowledgement |
| `/events` | Filters, snapshots, natural-language search |
| `/cameras/[id]/zones` | Restricted-zone polygon editor |
| `/admin` | Cameras, vehicles, roster, users |

```
web/
  app/
    layout.tsx
    providers.tsx
    alerts/page.tsx
    api/health/route.ts
  lib/{config.ts,useApi.ts,useAlerts.ts}
  public/
  next.config.ts
  Dockerfile
```

```ts
// next.config.ts
import type { NextConfig } from "next";
const config: NextConfig = { output: "standalone" };
export default config;
```

### Runtime configuration
`NEXT_PUBLIC_*` values are fixed at build time. To promote **one image** from staging to production, the server layout reads configuration at runtime.

```ts
// lib/config.ts
export type AppConfig = { apiUrl: string; tenantId: string; clientId: string; apiScope: string };
```

```tsx
// app/layout.tsx
import { connection } from "next/server";
import Providers from "./providers";

export default async function RootLayout({ children }: { children: React.ReactNode }) {
  await connection(); // render per request, so env vars are read at runtime
  const config = {
    apiUrl: process.env.API_URL!,
    tenantId: process.env.AZURE_TENANT_ID!,
    clientId: process.env.WEB_CLIENT_ID!,
    apiScope: process.env.API_SCOPE!,
  };
  return (
    <html lang="en"><body><Providers config={config}>{children}</Providers></body></html>
  );
}
```

### Authentication (Microsoft Entra ID)

```tsx
// app/providers.tsx
"use client";
import { createContext, useEffect, useState } from "react";
import { PublicClientApplication, InteractionType } from "@azure/msal-browser";
import { MsalProvider, MsalAuthenticationTemplate } from "@azure/msal-react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { AppConfig } from "@/lib/config";

export const ConfigContext = createContext<AppConfig | null>(null);

export default function Providers({ config, children }: { config: AppConfig; children: React.ReactNode }) {
  const [query] = useState(() => new QueryClient());
  const [msal, setMsal] = useState<PublicClientApplication | null>(null);

  useEffect(() => {
    const app = new PublicClientApplication({
      auth: {
        clientId: config.clientId,
        authority: `https://login.microsoftonline.com/${config.tenantId}`,
        redirectUri: window.location.origin,
      },
    });
    app.initialize().then(() => setMsal(app));
  }, [config]);

  if (!msal) return <p>Loading…</p>;
  return (
    <ConfigContext.Provider value={config}>
      <MsalProvider instance={msal}>
        <MsalAuthenticationTemplate
          interactionType={InteractionType.Redirect}
          authenticationRequest={{ scopes: [config.apiScope] }}
        >
          <QueryClientProvider client={query}>{children}</QueryClientProvider>
        </MsalAuthenticationTemplate>
      </MsalProvider>
    </ConfigContext.Provider>
  );
}
```

### API client

```ts
// lib/useApi.ts
"use client";
import { useCallback, useContext } from "react";
import { useMsal } from "@azure/msal-react";
import { ConfigContext } from "@/app/providers";

export function useApi() {
  const config = useContext(ConfigContext)!;
  const { instance, accounts } = useMsal();

  return useCallback(async <T,>(path: string, init: RequestInit = {}): Promise<T> => {
    const request = { scopes: [config.apiScope], account: accounts[0] };
    const token = await instance.acquireTokenSilent(request).catch(async (error) => {
      await instance.acquireTokenRedirect(request);
      throw error;
    });
    const res = await fetch(`${config.apiUrl}${path}`, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${token.accessToken}`,
      },
    });
    if (!res.ok) throw new Error(`API ${res.status}`);
    return res.json() as Promise<T>;
  }, [config, instance, accounts]);
}
```

### Real-time alerts

```ts
// lib/useAlerts.ts
"use client";
import { useEffect } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { WebPubSubClient } from "@azure/web-pubsub-client";
import { useApi } from "./useApi";

export type Alert = { id: string; type: string; camera: string; severity: string; time: string };

export function useAlerts() {
  const api = useApi();
  const cache = useQueryClient();
  const query = useQuery({ queryKey: ["alerts"], queryFn: () => api<Alert[]>("/api/v1/alerts") });

  useEffect(() => {
    const client = new WebPubSubClient({
      getClientAccessUrl: async () => (await api<{ url: string }>("/api/v1/realtime/negotiate")).url,
    });
    const refresh = () => { cache.invalidateQueries({ queryKey: ["alerts"] }); };
    client.on("connected", refresh);      // recover anything missed while offline
    client.on("group-message", refresh);
    client.on("server-message", refresh);
    client.start().catch(console.error);
    return () => client.stop();
  }, [api, cache]);

  return query;
}
```

```tsx
// app/alerts/page.tsx
"use client";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useAlerts } from "@/lib/useAlerts";
import { useApi } from "@/lib/useApi";

export default function AlertsPage() {
  const { data = [], isLoading, error } = useAlerts();
  const api = useApi();
  const cache = useQueryClient();
  const ack = useMutation({
    mutationFn: (id: string) => api(`/api/v1/alerts/${id}/ack`, { method: "POST" }),
    onSuccess: () => cache.invalidateQueries({ queryKey: ["alerts"] }),
  });

  if (isLoading) return <p>Loading alerts…</p>;
  if (error) return <p role="alert">Could not load alerts.</p>;
  return (
    <ul>
      {data.map((a) => (
        <li key={a.id}>
          <b>{a.severity}</b> {a.type} at {a.camera}
          <button onClick={() => ack.mutate(a.id)} disabled={ack.isPending}>Acknowledge</button>
        </li>
      ))}
    </ul>
  );
}
```

```ts
// app/api/health/route.ts
export const GET = () => Response.json({ status: "ok" });
```

### Live video
Browsers cannot play RTSP. MediaMTX on the edge converts it to WebRTC. Serve it over HTTPS (to avoid mixed-content blocking), require authentication and allow access only through LAN or VPN.

---

## 10. End-to-End Integration

1. Edge detects an event and writes it to the local outbox.
2. It sends the event to IoT Hub, which routes it to Service Bus.
3. `event-service` stores it and pushes it to the dashboard.
4. `alert-service` notifies the in-charge.
5. `ai-service` adds the summary and embedding afterwards.
6. Next.js refreshes its alert list; the user acknowledges.

**Event contract** (version it, and validate on arrival):

```json
{
  "schemaVersion": 1,
  "eventId": "uuid",
  "siteId": "uuid",
  "cameraId": "uuid",
  "type": "intrusion",
  "severity": "high",
  "confidence": 0.91,
  "occurredAt": "2026-12-31T05:02:00Z",
  "snapshotPath": "site/camera/eventId.jpg",
  "modelVersion": "general-1.4.0"
}
```

**api-gateway: negotiate endpoint**

```js
import express from "express";
import cors from "cors";
import { createRemoteJWKSet, jwtVerify } from "jose";
import { WebPubSubServiceClient } from "@azure/web-pubsub";

const app = express();
app.use(cors({ origin: process.env.WEB_ORIGIN }));

const tenant = process.env.AZURE_TENANT_ID;
const keys = createRemoteJWKSet(
  new URL(`https://login.microsoftonline.com/${tenant}/discovery/v2.0/keys`));
const hub = new WebPubSubServiceClient(process.env.WEBPUBSUB_CONNECTION, "alerts");

async function auth(req, res, next) {
  try {
    const token = req.headers.authorization?.replace("Bearer ", "");
    const { payload } = await jwtVerify(token, keys, {
      issuer: `https://login.microsoftonline.com/${tenant}/v2.0`,
      audience: process.env.API_AUDIENCE,
    });
    req.user = payload;
    next();
  } catch {
    res.sendStatus(401);
  }
}

app.get("/api/v1/realtime/negotiate", auth, async (req, res, next) => {
  try {
    const siteId = await siteForUser(req.user.oid);   // from the database, never from the client
    const { url } = await hub.getClientAccessToken({
      userId: req.user.oid, groups: [`site-${siteId}`],
    });
    res.json({ url });
  } catch (err) { next(err); }
});

app.listen(8080);
```

**event-service: consume and publish**

```js
import { ServiceBusClient } from "@azure/service-bus";
import { WebPubSubServiceClient } from "@azure/web-pubsub";

const bus = new ServiceBusClient(process.env.SERVICEBUS_CONNECTION);
const hub = new WebPubSubServiceClient(process.env.WEBPUBSUB_CONNECTION, "alerts");

bus.createReceiver("events").subscribe({
  async processMessage(msg) {
    const event = validateEvent(msg.body);
    await saveEventAndAlert(event);          // idempotent: ON CONFLICT DO NOTHING
    await enqueueFollowUps(event);           // alert and AI queues
    await hub.group(`site-${event.siteId}`).sendToAll({ id: event.eventId });
  },
  async processError(args) { console.error(args.error); },
});
```

`siteForUser`, `validateEvent`, `saveEventAndAlert` and `enqueueFollowUps` are application functions to implement. A thrown error makes Service Bus redeliver the message and eventually dead-letter it.

---

## 11. Docker

### Next.js (`web/Dockerfile`)

```dockerfile
FROM node:24-alpine AS deps
WORKDIR /app
COPY package*.json ./
RUN npm ci

FROM node:24-alpine AS build
WORKDIR /app
COPY --from=deps /app/node_modules ./node_modules
COPY . .
RUN npm run build

FROM node:24-alpine
WORKDIR /app
ENV NODE_ENV=production PORT=3000 HOSTNAME=0.0.0.0
COPY --from=build /app/public ./public
COPY --from=build --chown=node:node /app/.next/standalone ./
COPY --from=build --chown=node:node /app/.next/static ./.next/static
USER node
EXPOSE 3000
CMD ["node", "server.js"]
```

### Node service (`services/<name>/Dockerfile`)

```dockerfile
FROM node:24-alpine AS build
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
RUN npm run build && npm prune --omit=dev

FROM node:24-alpine
WORKDIR /app
ENV NODE_ENV=production
COPY --from=build /app/package.json ./
COPY --from=build /app/node_modules ./node_modules
COPY --from=build /app/dist ./dist
USER node
CMD ["node", "dist/index.js"]
```

### AI service (`services/ai-service/Dockerfile`)

```dockerfile
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd -m app
USER app
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Add a `.dockerignore` with `node_modules`, `.next`, `.env*`, `.git`.
Edge inference images must use a CUDA/TensorRT base that matches the edge server's driver.

### Local development (`docker-compose.yml`)

```yaml
services:
  db:
    image: pgvector/pgvector:pg17
    environment: { POSTGRES_PASSWORD: localdev, POSTGRES_DB: vision }
    ports: ["5432:5432"]
    volumes: ["dbdata:/var/lib/postgresql/data"]
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U postgres -d vision"]
      interval: 5s
      retries: 10
  redis:
    image: redis:7-alpine
  mediamtx:
    image: bluenviron/mediamtx:latest   # pin a tested version
    ports: ["8554:8554", "8889:8889", "8189:8189/udp"]
  api:
    build: ./services/api-gateway
    env_file: .env
    ports: ["8080:8080"]
    depends_on: { db: { condition: service_healthy } }
  web:
    build: ./web
    env_file: .env
    ports: ["3000:3000"]
    depends_on: [api]
volumes:
  dbdata:
```

Service Bus, Web PubSub and Azure OpenAI use development resources in Azure.

```bash
cp .env.example .env
docker compose up --build
```

```
# .env.example
API_URL=http://localhost:8080
WEB_ORIGIN=http://localhost:3000
AZURE_TENANT_ID=
WEB_CLIENT_ID=
API_SCOPE=api://<api-client-id>/access
API_AUDIENCE=<api-client-id>
DATABASE_URL=postgresql://postgres:localdev@db:5432/vision
SERVICEBUS_CONNECTION=
WEBPUBSUB_CONNECTION=
AZURE_OPENAI_BASE_URL=https://<resource>.openai.azure.com/openai/v1/
AZURE_OPENAI_API_KEY=
PRIMARY_DEPLOYMENT=gpt-5.2
FALLBACK_DEPLOYMENT=gpt-5.4-mini
EMBEDDING_DEPLOYMENT=text-embedding-3-large
```

---

## 12. CI/CD with GitHub Actions

```
Pull request → lint, test, build
Merge to main → build images once → staging → smoke test → approval → production
```

### `.github/workflows/ci.yml`

```yaml
name: CI
on:
  pull_request:
  workflow_call:
permissions:
  contents: read

jobs:
  node:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        dir: [web, services/api-gateway, services/event-service, services/alert-service]
    defaults:
      run:
        working-directory: ${{ matrix.dir }}
    steps:
      - uses: actions/checkout@v5
      - uses: actions/setup-node@v5
        with:
          node-version: 24
          cache: npm
          cache-dependency-path: ${{ matrix.dir }}/package-lock.json
      - run: npm ci
      - run: npm run lint
      - run: npm test --if-present
      - run: npm run build
      - run: npm audit --omit=dev --audit-level=high

  python:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v5
      - uses: actions/setup-python@v6
        with: { python-version: "3.12" }
      - run: pip install -r services/ai-service/requirements.txt pytest ruff pip-audit
      - run: ruff check services/ai-service
      - run: pytest services/ai-service
      - run: pip-audit -r services/ai-service/requirements.txt
```

### `.github/workflows/deploy.yml`

```yaml
name: Deploy
on:
  push:
    branches: [main]
permissions:
  contents: read
  id-token: write        # OIDC login, no stored Azure password
concurrency:
  group: deploy-main
  cancel-in-progress: false

jobs:
  ci:
    uses: ./.github/workflows/ci.yml

  build:
    needs: ci
    runs-on: ubuntu-latest
    strategy:
      matrix:
        include:
          - { name: web, context: web }
          - { name: api-gateway, context: services/api-gateway }
          - { name: event-service, context: services/event-service }
          - { name: alert-service, context: services/alert-service }
          - { name: ai-service, context: services/ai-service }
    steps:
      - uses: actions/checkout@v5
      - uses: azure/login@v2
        with:
          client-id: ${{ vars.AZURE_CLIENT_ID }}
          tenant-id: ${{ vars.AZURE_TENANT_ID }}
          subscription-id: ${{ vars.AZURE_SUBSCRIPTION_ID }}
      - run: az acr login --name ${{ vars.ACR_NAME }}
      - run: |
          IMAGE=${{ vars.ACR_NAME }}.azurecr.io/${{ matrix.name }}:${{ github.sha }}
          docker build -t "$IMAGE" ${{ matrix.context }}
          docker push "$IMAGE"

  staging:
    needs: build
    uses: ./.github/workflows/release.yml
    with: { environment: staging }

  production:
    needs: staging
    uses: ./.github/workflows/release.yml
    with: { environment: production }
```

### `.github/workflows/release.yml`

```yaml
name: Release
on:
  workflow_call:
    inputs:
      environment: { required: true, type: string }
permissions:
  contents: read
  id-token: write

jobs:
  release:
    runs-on: ubuntu-latest
    environment: ${{ inputs.environment }}   # production requires reviewers
    steps:
      - uses: azure/login@v2
        with:
          client-id: ${{ vars.AZURE_CLIENT_ID }}
          tenant-id: ${{ vars.AZURE_TENANT_ID }}
          subscription-id: ${{ vars.AZURE_SUBSCRIPTION_ID }}
      - name: Update container apps
        run: |
          for app in web api-gateway event-service alert-service ai-service; do
            az containerapp update \
              --name "$app" \
              --resource-group "${{ vars.RESOURCE_GROUP }}" \
              --image "${{ vars.ACR_NAME }}.azurecr.io/$app:${{ github.sha }}"
          done
      - name: Smoke test
        run: |
          curl --fail --retry 10 --retry-delay 6 --retry-all-errors "${{ vars.WEB_URL }}/api/health"
          curl --fail --retry 10 --retry-delay 6 --retry-all-errors "${{ vars.API_URL }}/health"
```

### One-time setup
- Run the Bicep in `infra/` to create the container apps, registry, probes and identities.
- Create Entra federated credentials for the `main` branch (build job) and for the `staging` and `production` environments (release jobs).
- Grant `AcrPush` to the build identity and `Contributor` scoped to the resource group to release identities.
- Give each container app's managed identity `AcrPull`.
- Set repository and environment variables used above; add required reviewers to `production`.
- Run database migrations as a separate, backward-compatible step before the app update.
- Add a `/health` endpoint to `api-gateway`.
- Enable Dependabot, pin third-party actions to commit SHAs and enable image scanning in ACR (Defender for Containers).

**Rollback:** update the container app to the previous image SHA.

### Edge deployment
Edge images are built separately and rolled out through IoT Edge, one pilot device first:

```bash
az extension add --name azure-iot
az iot edge deployment create \
  --deployment-id "vision-$VERSION" \
  --hub-name "$IOT_HUB" \
  --content infra/edge/deployment.json \
  --target-condition "tags.ring='pilot'" \
  --priority "$PRIORITY"   # higher than the previous deployment
```

---

## 13. Azure Deployment

| Component | Service |
|---|---|
| Next.js and backend | Container Apps (at least 2 replicas for critical apps) |
| Images | Container Registry |
| Edge | IoT Edge and IoT Hub |
| Data | PostgreSQL Flexible Server, Managed Redis, Blob Storage |
| Messaging | Service Bus, Web PubSub |
| Entry point | Front Door with WAF |
| Secrets and identity | Key Vault, Managed Identity, Entra ID |
| Monitoring | Azure Monitor, Application Insights |

The samples use connection strings for clarity. In production, prefer Managed Identity; keep any remaining secrets in Key Vault.

---

## 14. Security and Privacy
- Separate camera VLAN, no direct internet access, no default passwords
- TLS in transit and encryption at rest
- Role-based access, MFA and audit logs; site-level data filtering on **every** API query
- Short-lived links for snapshots
- Defined retention periods for video and number plates
- Have legal review DPDP Act obligations
- Treat search text as untrusted input to the LLM

---

## 15. Reliability, Monitoring and Testing

| Failure | Handling |
|---|---|
| Camera down | Reconnect with backoff and raise an operations alert |
| Internet down | Local siren continues; outbox syncs later |
| GPU server down | Standby server takes over |
| LLM down | Fallback model, then template |
| Bad message | Dead-letter queue |

**Monitor:** frame age, inference p95, GPU usage, queue depth, notification failures, acknowledgement time and LLM token cost.

**Test:** unit tests for rules; recorded-video integration tests; 40–60 simulated streams for load; failure injection; golden-dataset model regression; 72-hour soak test.

**Model release:** label → train → evaluate → register → export on edge hardware → shadow mode → pilot cameras → full rollout.

---

## 16. Limitations and Licensing
- Accuracy falls with fog, glare, occlusion and dirty or non-standard plates
- Steam, dust, welding and headlights can cause false fire alerts
- Blind spots are not covered
- A single edge server is a single point of failure

**Licensing:** Ultralytics YOLOv8 is AGPL-3.0. Commercial or closed-source internal use needs an [Ultralytics Enterprise License](https://ultralytics.com/licenses), unless the whole project is released under AGPL-3.0.
