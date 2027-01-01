# Title: MySQL Error 2006 Server Has Gone Away

## Symptoms
- `SQLSTATE[HY000]: General error: 2006 MySQL server has gone away`

## Root Cause
The server closed an idle connection after `wait_timeout` / `interactive_timeout`, dropped a packet exceeding `max_allowed_packet`, or crashed (e.g. OOM).

## Remediation
1. Check MySQL timeout variables and uptime:
   ```sql
   SHOW VARIABLES LIKE '%timeout%';
   SHOW STATUS LIKE 'Uptime';
   ```
2. Verify `max_allowed_packet` is large enough for the query.
3. Enable connection pool ping/reconnect (`pool_pre_ping=True`) in the application and align `wait_timeout` appropriately.

## Source
- Reviewed from StackOverflow #33250453 (score: 45/24): https://stackoverflow.com/questions/33250453
