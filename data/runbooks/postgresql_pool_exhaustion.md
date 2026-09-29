# Title: PostgreSQL Connection Pool Exhaustion

## Symptoms
- `FATAL: remaining connection slots are reserved for non-replication superuser connections`
- `org.postgresql.util.PSQLException: FATAL: sorry, too many clients already`
- `HikariPool-1 - Connection is not available, request timed out after 30000ms`
- HTTP 500 / 503 errors on application services attempting to acquire database connections.

## Root Cause
The number of active backend client connections has reached or exceeded PostgreSQL's `max_connections` limit. Typical root causes:
1. Application connection leak (unclosed connections / long-running hanging transactions in microservices).
2. Spikes in inbound traffic without connection pooling or reverse-proxy rate limiting.
3. HikariCP / Django / SQLAlchemy pool sizing configured higher than PostgreSQL capacity.

## Remediation
1. Inspect currently active and idle connections in PostgreSQL:
```sql
SELECT pid, usename, client_addr, state, query_start, age(clock_timestamp(), query_start) AS duration, query
FROM pg_stat_activity
WHERE state != 'idle'
ORDER BY query_start ASC;
```

2. Terminate long-running or stuck idle transactions:
```sql
-- Terminate specific stuck PID
SELECT pg_terminate_backend(12345);

-- Terminate idle-in-transaction sessions older than 5 minutes
SELECT pg_terminate_backend(pid)
FROM pg_stat_activity
WHERE state = 'idle in transaction'
  AND age(clock_timestamp(), state_change) > interval '5 minutes';
```

3. Temporary emergency increase of `max_connections` (requires Postgres reload or restart depending on parameters):
```bash
# Check current config
sudo -u postgres psql -c "SHOW max_connections;"

# Increase connections in postgresql.conf
sudo sed -i "s/^max_connections = .*/max_connections = 300/" /etc/postgresql/*/main/postgresql.conf
sudo systemctl restart postgresql
```

4. Verify PgBouncer connection pooler service:
```bash
sudo systemctl status pgbouncer
sudo systemctl restart pgbouncer
```
