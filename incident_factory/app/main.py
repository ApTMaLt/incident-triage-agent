"""Instrumented microservice reused as order-svc and billing-svc (shared PG/Redis, no label leaks)."""

import logging
import os
import time

import psycopg
import redis
from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

SERVICE_NAME = os.getenv("SERVICE_NAME", "order-svc")
logging.basicConfig(level=logging.INFO, format=f"%(asctime)s %(levelname)s {SERVICE_NAME} %(message)s")
logger = logging.getLogger(SERVICE_NAME)

app = FastAPI(title=f"Incident Factory ({SERVICE_NAME})")

REQUESTS = Counter("shop_requests_total", "Total HTTP requests", ["service", "endpoint", "status"])
LATENCY = Histogram("shop_request_duration_seconds", "Request latency seconds", ["service", "endpoint"])
DEPENDENCY_ERRORS = Counter(
    "shop_dependency_errors_total",
    "Total outbound dependency errors",
    ["service", "dependency"],
)
DEPENDENCY_RETRIES = Counter(
    "shop_retries_total",
    "Total outbound dependency retries",
    ["service", "dependency"],
)
DEPENDENCY_LATENCY = Histogram(
    "shop_dependency_duration_seconds",
    "Outbound dependency latency seconds",
    ["service", "dependency"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0),
)
DEPENDENCY_INFLIGHT = Gauge(
    "shop_dependency_in_flight",
    "In-flight outbound dependency calls",
    ["service", "dependency"],
)

PG_DSN = (
    f"host={os.getenv('PG_HOST', 'toxiproxy')} port={os.getenv('PG_PORT', '15432')} "
    f"dbname={os.getenv('PG_DB', 'shop')} user={os.getenv('PG_USER', 'app')} "
    f"password={os.getenv('PG_PASSWORD', 'factory_pg_password')} connect_timeout=2"
)
REDIS_HOST = os.getenv("REDIS_HOST", "toxiproxy")
REDIS_PORT = int(os.getenv("REDIS_PORT", "16379"))


def _query_postgres(delay_ms: int = 0) -> object:
    dep_started = time.perf_counter()
    DEPENDENCY_INFLIGHT.labels(service=SERVICE_NAME, dependency="postgresql").inc()
    try:
        with psycopg.connect(PG_DSN) as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE TABLE IF NOT EXISTS items (id INT PRIMARY KEY, note TEXT)")
                cur.execute("INSERT INTO items (id, note) VALUES (1, 'seed') ON CONFLICT (id) DO NOTHING")
                if delay_ms > 0:
                    cur.execute("SELECT pg_sleep(%s)", (delay_ms / 1000.0,))
                cur.execute("SELECT id, note FROM items WHERE id = 1 FOR SHARE")
                return cur.fetchone()
    except Exception:
        DEPENDENCY_ERRORS.labels(service=SERVICE_NAME, dependency="postgresql").inc()
        raise
    finally:
        DEPENDENCY_INFLIGHT.labels(service=SERVICE_NAME, dependency="postgresql").dec()
        DEPENDENCY_LATENCY.labels(service=SERVICE_NAME, dependency="postgresql").observe(
            time.perf_counter() - dep_started
        )


def _call_redis(
    key: str = "hot:1",
    write: bool = False,
    retries: int = 0,
    timeout_s: float = 2.0,
    hold_ms: float = 0.0,
) -> object:
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        if attempt > 0:
            DEPENDENCY_RETRIES.labels(service=SERVICE_NAME, dependency="redis").inc()
        dep_started = time.perf_counter()
        DEPENDENCY_INFLIGHT.labels(service=SERVICE_NAME, dependency="redis").inc()
        client = None
        try:
            client = redis.Redis(
                host=REDIS_HOST,
                port=REDIS_PORT,
                socket_connect_timeout=timeout_s,
                socket_timeout=timeout_s,
            )
            if write:
                client.set(f"tmp:{time.time_ns()}", "x" * 1024)
            value = client.get(key)
            if hold_ms > 0:
                time.sleep(hold_ms / 1000.0)
            return value
        except Exception as exc:
            last_exc = exc
            DEPENDENCY_ERRORS.labels(service=SERVICE_NAME, dependency="redis").inc()
        finally:
            if client is not None:
                client.close()
            DEPENDENCY_INFLIGHT.labels(service=SERVICE_NAME, dependency="redis").dec()
            DEPENDENCY_LATENCY.labels(service=SERVICE_NAME, dependency="redis").observe(
                time.perf_counter() - dep_started
            )
    assert last_exc is not None
    raise last_exc


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": SERVICE_NAME}


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/orders")
def get_orders(response: Response, delay_ms: int = 0) -> dict[str, object]:
    started = time.perf_counter()
    status = "200"
    try:
        row = _query_postgres(delay_ms=delay_ms)
        return {"ok": True, "service": SERVICE_NAME, "item": row}
    except Exception as exc:
        status = "500"
        response.status_code = 500
        logger.error("request failed on /orders: %s: %s", exc.__class__.__name__, exc)
        return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}
    finally:
        REQUESTS.labels(service=SERVICE_NAME, endpoint="/orders", status=status).inc()
        LATENCY.labels(service=SERVICE_NAME, endpoint="/orders").observe(time.perf_counter() - started)


@app.get("/billing")
def get_billing(response: Response, delay_ms: int = 0) -> dict[str, object]:
    started = time.perf_counter()
    status = "200"
    try:
        row = _query_postgres(delay_ms=delay_ms)
        return {"ok": True, "service": SERVICE_NAME, "billing_item": row}
    except Exception as exc:
        status = "500"
        response.status_code = 500
        logger.error("request failed on /billing: %s: %s", exc.__class__.__name__, exc)
        return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}
    finally:
        REQUESTS.labels(service=SERVICE_NAME, endpoint="/billing", status=status).inc()
        LATENCY.labels(service=SERVICE_NAME, endpoint="/billing").observe(time.perf_counter() - started)


@app.post("/orders/upload")
async def upload_order(request: Request) -> dict[str, object]:
    body = await request.body()
    logger.info("uploaded payload bytes=%d", len(body))
    REQUESTS.labels(service=SERVICE_NAME, endpoint="/orders/upload", status="200").inc()
    return {"ok": True, "bytes": len(body)}


@app.get("/cache")
def get_cache(
    response: Response,
    key: str = "hot:1",
    write: bool = False,
    retries: int = 0,
) -> dict[str, object]:
    started = time.perf_counter()
    status = "200"
    try:
        val = _call_redis(key=key, write=write, retries=retries)
        if val is None and key.startswith("miss:"):
            logger.warning("cache miss for key=%s (fallback to origin)", key)
        return {"ok": True, "service": SERVICE_NAME, "hit": val is not None}
    except Exception as exc:
        status = "500"
        response.status_code = 500
        logger.error("request failed on /cache: %s: %s", exc.__class__.__name__, exc)
        return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}
    finally:
        REQUESTS.labels(service=SERVICE_NAME, endpoint="/cache", status=status).inc()
        LATENCY.labels(service=SERVICE_NAME, endpoint="/cache").observe(time.perf_counter() - started)


@app.get("/checkout")
def checkout(response: Response, retries: int = 2) -> dict[str, object]:
    """Realistic cascade path: tries Redis first (with retries); on Redis failure falls back to Postgres."""
    started = time.perf_counter()
    status = "200"
    degraded_fallback = False
    try:
        try:
            _call_redis(key="cart:1", retries=retries, timeout_s=0.4)
        except Exception as exc:
            degraded_fallback = True
            logger.warning("cache fallback triggered on /checkout: %s", exc.__class__.__name__)
        # On degraded Redis, fallback hits shared Postgres (creating cascade pressure under load).
        row = _query_postgres(delay_ms=0)
        return {"ok": True, "service": SERVICE_NAME, "fallback": degraded_fallback, "item": row}
    except Exception as exc:
        status = "500"
        response.status_code = 500
        logger.error("request failed on /checkout: %s: %s", exc.__class__.__name__, exc)
        return {"ok": False, "fallback": degraded_fallback, "error": f"{exc.__class__.__name__}: {exc}"}
    finally:
        REQUESTS.labels(service=SERVICE_NAME, endpoint="/checkout", status=status).inc()
        LATENCY.labels(service=SERVICE_NAME, endpoint="/checkout").observe(time.perf_counter() - started)


@app.get("/orders/idle_tx")
def get_orders_idle_tx(response: Response, idle_ms: int = 500) -> dict[str, object]:
    """Open a transaction, stay idle in it, then reuse the connection (idle-in-tx timeout probe)."""
    started = time.perf_counter()
    dep_started = time.perf_counter()
    status = "200"
    DEPENDENCY_INFLIGHT.labels(service=SERVICE_NAME, dependency="postgresql").inc()
    try:
        with psycopg.connect(PG_DSN) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
            time.sleep(idle_ms / 1000.0)
            with conn.cursor() as cur:
                cur.execute("SELECT id, note FROM items WHERE id = 1")
                row = cur.fetchone()
        return {"ok": True, "service": SERVICE_NAME, "item": row}
    except Exception as exc:
        DEPENDENCY_ERRORS.labels(service=SERVICE_NAME, dependency="postgresql").inc()
        status = "500"
        response.status_code = 500
        logger.error("request failed on /orders/idle_tx: %s: %s", exc.__class__.__name__, exc)
        return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}
    finally:
        DEPENDENCY_INFLIGHT.labels(service=SERVICE_NAME, dependency="postgresql").dec()
        DEPENDENCY_LATENCY.labels(service=SERVICE_NAME, dependency="postgresql").observe(
            time.perf_counter() - dep_started
        )
        REQUESTS.labels(service=SERVICE_NAME, endpoint="/orders/idle_tx", status=status).inc()
        LATENCY.labels(service=SERVICE_NAME, endpoint="/orders/idle_tx").observe(time.perf_counter() - started)


@app.get("/checkout_hold")
def checkout_hold(response: Response, retries: int = 0) -> dict[str, object]:
    """Hold a Postgres connection while waiting on Redis (cascade pressure path)."""
    started = time.perf_counter()
    dep_started = time.perf_counter()
    status = "200"
    DEPENDENCY_INFLIGHT.labels(service=SERVICE_NAME, dependency="postgresql").inc()
    try:
        with psycopg.connect(PG_DSN) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
            _call_redis(key="cart:1", retries=retries, timeout_s=2.0)
            with conn.cursor() as cur:
                cur.execute("SELECT id, note FROM items WHERE id = 1")
                row = cur.fetchone()
        return {"ok": True, "service": SERVICE_NAME, "item": row}
    except Exception as exc:
        DEPENDENCY_ERRORS.labels(service=SERVICE_NAME, dependency="postgresql").inc()
        status = "500"
        response.status_code = 500
        logger.error("request failed on /checkout_hold: %s: %s", exc.__class__.__name__, exc)
        return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}
    finally:
        DEPENDENCY_INFLIGHT.labels(service=SERVICE_NAME, dependency="postgresql").dec()
        DEPENDENCY_LATENCY.labels(service=SERVICE_NAME, dependency="postgresql").observe(
            time.perf_counter() - dep_started
        )
        REQUESTS.labels(service=SERVICE_NAME, endpoint="/checkout_hold", status=status).inc()
        LATENCY.labels(service=SERVICE_NAME, endpoint="/checkout_hold").observe(time.perf_counter() - started)


@app.get("/slow")
def slow(response: Response, delay_ms: int = 3000) -> dict[str, object]:
    """Dependency-free slow response used to exercise proxy read timeouts."""
    started = time.perf_counter()
    time.sleep(delay_ms / 1000.0)
    REQUESTS.labels(service=SERVICE_NAME, endpoint="/slow", status="200").inc()
    LATENCY.labels(service=SERVICE_NAME, endpoint="/slow").observe(time.perf_counter() - started)
    return {"ok": True, "service": SERVICE_NAME, "delay_ms": delay_ms}


@app.get("/cache/hold")
def get_cache_hold(response: Response, hold_ms: int = 500) -> dict[str, object]:
    """Hold a Redis connection open for hold_ms (maxclients drift probe)."""
    started = time.perf_counter()
    status = "200"
    try:
        val = _call_redis(key="hot:1", hold_ms=hold_ms)
        return {"ok": True, "service": SERVICE_NAME, "hit": val is not None}
    except Exception as exc:
        status = "500"
        response.status_code = 500
        logger.error("request failed on /cache/hold: %s: %s", exc.__class__.__name__, exc)
        return {"ok": False, "error": f"{exc.__class__.__name__}: {exc}"}
    finally:
        REQUESTS.labels(service=SERVICE_NAME, endpoint="/cache/hold", status=status).inc()
        LATENCY.labels(service=SERVICE_NAME, endpoint="/cache/hold").observe(time.perf_counter() - started)
