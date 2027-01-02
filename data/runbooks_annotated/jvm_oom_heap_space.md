# Title: JVM OutOfMemoryError Java Heap Space

## Symptoms
- `java.lang.OutOfMemoryError: Java heap space`
- `GC overhead limit exceeded`
- Sudden spike in CPU utilization (Full GC thrashing / stop-the-world pauses).
- Kubernetes pod liveness probe timeout leading to restarts or container crashes.

## Root Cause
The Java Virtual Machine cannot allocate memory for an object because the active heap usage has reached `-Xmx` (maximum heap size) and Garbage Collection cannot reclaim sufficient space. Typical causes:
1. Memory leak (unbounded cache, static collection accumulating objects, unclosed streams/sessions).
2. Processing unexpectedly large payloads (e.g., massive file upload or unbounded database query without pagination).
3. Heap size configured too low for peak transactional load.

## Remediation
1. Verify heap dump trigger flags and capture live heap memory summary:
```bash
# Check JVM process ID
jcmd

# Trigger heap dump if process is still responding
jcmd <PID> GC.heap_dump /var/log/jvm/heap_dump_$(date +%s).hprof

# Or view class histogram to spot leaking objects
jcmd <PID> GC.class_histogram | head -n 30
```

2. Immediate recovery (restart pod / service to restore availability):
```bash
# In Kubernetes
kubectl rollout restart deployment/billing-service -n production

# On Systemd host
sudo systemctl restart billing-service
```

3. Increase JVM Heap Memory in environment / startup flags:
```bash
# Ensure Heap does not exceed 75% of container RAM limit
JAVA_OPTS="-Xms4g -Xmx4g -XX:+UseG1GC -XX:+HeapDumpOnOutOfMemoryError -XX:HeapDumpPath=/var/log/jvm/"
```

4. Analyze the generated `.hprof` file using Eclipse Memory Analyzer (MAT) or VisualVM to locate memory leaks.

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "oom",
  "http_code": null,
  "log_template": "jvm outofmemoryerror java heap space",
  "service": "jvm"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "tail",
    "-n",
    "100",
    "/var/log/app.log"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "Java heap space"
  },
  "contradict": {
    "op": "contains",
    "path": "stdout",
    "value": "GC overhead limit exceeded"
  },
  "target": "app"
}
```
