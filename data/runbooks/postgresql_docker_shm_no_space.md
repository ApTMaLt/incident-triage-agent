# Title: PostgreSQL Could Not Resize Shared Memory Segment (Docker /dev/shm)

## Symptoms
- `pq: could not resize shared memory segment "/PostgreSQL.<id>" to <N> bytes: No space left on device`.

## Root Cause
Docker defaults `/dev/shm` to `64 MB`, which is too small for PostgreSQL parallel query execution and large hash joins.

## Remediation
1. Check `/dev/shm` size inside the container:
   ```bash
   docker exec <postgres-container> df -h /dev/shm
   ```
2. Increase shared memory via `--shm-size=1g` in `docker run` or `shm_size: 1g` in `docker-compose.yml` (or Kubernetes memory-backed `emptyDir` mounted at `/dev/shm`).
3. Recreate the PostgreSQL container with the larger shared memory limit.

## Source
- Reviewed from StackOverflow #56751565 (score: 102/229): https://stackoverflow.com/questions/56751565
