"""Tiny instrumented microservice talking to Postgres and Redis via Toxiproxy (no root-service label leaks)."""

import logging
import os
import time

import psycopg
import redis
from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("factory-app")

app = FastAPI(title="Incident Factory Shop App")

REQUESTS = Counter("shop_requests_total", "Total HTTP requests", ["endpoint", "status"])
LATENCY = Histogram("shop_request_duration_seconds", "Request latency seconds", ["endpoint"])
DEPENDENCY_ERRORS = Counter(
    "shop_dependency_errors_total",
    "Total outbound dependency errors",
    ["dependency"],
)
DEPENDENCY_LATENCY = Histogram(
    "shop_dependency_duration_seconds",
    "Outbound dependency latency seconds",
    ["dependency"],
)
DEPENDENCY_INFLIGHT = Gauge(
    "shop_dependency_in_flight",
    "In-flight outbound dependency calls",
    ["dependency"],
)

PG_DSN = (
    f"host={os.getenv('PG_HOST', 'toxiproxy')} port={os.getenv('PG_PORT', '15432')} "
    f"dbname={os.getenv('PG_DB', 'shop')} user={os.getenv('PG_USER', 'app')} "
    f"password={os.getenv('PG_PASSWORD', 'factory_pg_password')} connect_timeout=2"
)
REDIS_HOST = os.getenv("REDIS_HOST", "toxiproxy")
REDIS_PORT = int(os.getenv("REDIS_PORT", "16379"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/orders")
def get_orders(response: Response) -> dict[str, object]:
    started = time.perf_counter()
    status = "200"
    try:
        dep_started = time.perf_counter()
        DEPENDENCY_INFLIGHT.labels(dependency="postgresql").inc()
        try:
            with psycopg.connect(PG_DSN) as conn:
                with conn.cursor() as cur:
                    cur.execute("CREATE TABLE IF NOT EXISTS items (id INT PRIMARY KEY, note TEXT)")
                    cur.execute("INSERT INTO items (id, note) VALUES (1, 'seed') ON CONFLICT (id) DO NOTHING")
                    cur.execute("SELECT id, note FROM items WHERE id = 1 FOR SHARE")
                    row = cur.fetchone()
        except Exception:
            DEPENDENCY_ERRORS.labels(dependency="postgresql").inc()
            raise
        finally:
            DEPENDENCY_INFLIGHT.labels(dependency="postgresql").dec()
            DEPENDENCY_LATENCY.labels(dependency="postgresql").observe(time.perf_counter() - dep_started)
        return {"ok": True, "item": row}
    except Exception as exc:
        status = "500"
        response.status_code = 500
        # Log like a real service: exception class and driver message only (no artificial service prefix).
        logger.error("request failed on /orders: %s: %s", exc.__class__.__name__, exc)
        return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}
    finally:
        REQUESTS.labels(endpoint="/orders", status=status).inc()
        LATENCY.labels(endpoint="/orders").observe(time.perf_counter() - started)


@app.post("/orders/upload")
async def upload_order(request: Request) -> dict[str, object]:
    body = await request.body()
    logger.info("uploaded payload bytes=%d", len(body))
    REQUESTS.labels(endpoint="/orders/upload", status="200").inc()
    return {"ok": True, "bytes": len(body)}


@app.get("/cache")
def get_cache(response: Response, key: str = "hot:1", write: bool = False) -> dict[str, object]:
    started = time.perf_counter()
    status = "200"
    try:
        dep_started = time.perf_counter()
        DEPENDENCY_INFLIGHT.labels(dependency="redis").inc()
        try:
            client = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, socket_connect_timeout=2, socket_timeout=2)
            if write:
                client.set(f"tmp:{time.time_ns()}", "x" * 1024)
            val = client.get(key)
        except Exception:
            DEPENDENCY_ERRORS.labels(dependency="redis").inc()
            raise
        finally:
            DEPENDENCY_INFLIGHT.labels(dependency="redis").dec()
            DEPENDENCY_LATENCY.labels(dependency="redis").observe(time.perf_counter() - dep_started)
        if val is None and key.startswith("miss:"):
            logger.warning("cache miss for key=%s (fallback to origin)", key)
        return {"ok": True, "hit": val is not None}
    except Exception as exc:
        status = "500"
        response.status_code = 500
        # Log like a real service: exception class and driver message only (no artificial service prefix).
        logger.error("request failed on /cache: %s: %s", exc.__class__.__name__, exc)
        return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}
    finally:
        REQUESTS.labels(endpoint="/cache", status=status).inc()
        LATENCY.labels(endpoint="/cache").observe(time.perf_counter() - started)
