# Title: Apache Airflow Scheduler Heartbeat Timeout and Tasks Stuck Queued

## Symptoms
- `The scheduler does not appear to be running. Last heartbeat was received ... seconds ago`
- `AirflowTaskTimeout: Task timed out after 300 seconds in queued state`
- DAG runs are stuck in queued or running state without task instances progressing.

## Root Cause
The Airflow scheduler process became deadlocked due to database connection starvation on the metadata database, OOM crash on DAG parsing threads, or resource contention on Celery/Kubernetes executor.

## Remediation
1. Inspect Airflow scheduler service status and processes:
```bash
sudo systemctl status airflow-scheduler
ps aux | grep "airflow scheduler"
```

2. Check metadata database connection count (PostgreSQL):
```sql
SELECT count(*) FROM pg_stat_activity WHERE application_name LIKE '%Airflow%';
```

3. Clear stuck task instances in Airflow CLI:
```bash
airflow tasks clear -s 2026-09-01 -e 2026-09-30 -y <dag_id>
```

4. Restart Airflow scheduler service safely:
```bash
sudo systemctl restart airflow-scheduler
sudo systemctl restart airflow-triggerer
```

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "timeout",
  "http_code": null,
  "log_template": "airflow scheduler heartbeat timeout tasks stuck queued",
  "service": "airflow"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ps",
    "aux"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "airflow"
  },
  "target": "airflow"
}
```
