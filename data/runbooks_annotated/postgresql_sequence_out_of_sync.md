# Title: PostgreSQL Sequence Out of Sync (Duplicate Key on Insert)

## Symptoms
- `duplicate key value violates unique constraint "<table_pkey>"` when inserting new rows after bulk imports or manual ID inserts.

## Root Cause
PostgreSQL's auto-increment sequence lagged behind the maximum existing primary key value in the table.

## Remediation
1. Inspect the sequence name and current max ID:
   ```sql
   SELECT MAX(id) FROM <table>;
   ```
2. Reset the sequence to the current maximum ID safely:
   ```sql
   SELECT setval(pg_get_serial_sequence('<table>', 'id'), (SELECT MAX(id) FROM <table>));
   ```
3. Confirm the next insert succeeds without primary key collision.

## Source
- Reviewed from StackOverflow #11068800 (score: 102/88): https://stackoverflow.com/questions/11068800
