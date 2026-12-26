# Title: Docker Socket Permission Denied

## Symptoms
- `Got permission denied while trying to connect to the Docker daemon socket at unix:///var/run/docker.sock`.

## Root Cause
The current Linux user does not belong to the `docker` group and lacks permission to access `/var/run/docker.sock`.

## Remediation
1. Check current group membership and socket ownership:
   ```bash
   id
   ls -l /var/run/docker.sock
   ```
2. Add the user to the `docker` group (never set `chmod 777` on the Docker socket):
   ```bash
   sudo groupadd -f docker
   sudo usermod -aG docker "$USER"
   newgrp docker
   ```
3. Verify non-root Docker access:
   ```bash
   docker ps
   ```

## Source
- Reviewed from StackOverflow #48957195 (score: 1421/2673): https://stackoverflow.com/questions/48957195
