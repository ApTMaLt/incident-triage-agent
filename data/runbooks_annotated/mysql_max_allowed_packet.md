# Title: MySQL Packet for Query Is Too Large (max_allowed_packet)

## Symptoms
- `ERROR 1153 (08S01): Got a packet bigger than 'max_allowed_packet' bytes`

## Root Cause
A single SQL statement, BLOB, or bulk INSERT exceeds MySQL's `max_allowed_packet` server or client limit.

## Remediation
1. Check current server packet size:
   ```sql
   SHOW VARIABLES LIKE 'max_allowed_packet';
   ```
2. Increase `max_allowed_packet` in `my.cnf` (e.g. `64M`) or pass `--max-allowed-packet=67108864` to the MySQL Docker container command.
3. Also pass `--max_allowed_packet=64M` to `mysql` / `mysqldump` clients when restoring large dumps.

## Source
- Reviewed from StackOverflow #39369367 (score: 53/117): https://stackoverflow.com/questions/39369367
