# Title: JVM OutOfMemoryError GC Overhead Limit Exceeded

## Symptoms
- `java.lang.OutOfMemoryError: GC overhead limit exceeded`

## Root Cause
The JVM spends over 98% of CPU time performing garbage collection while recovering less than 2% of heap memory — caused by an undersized heap, memory leak, or excessive temporary object allocation.

## Remediation
1. Check current JVM heap flags and GC activity:
   ```bash
   jstat -gcutil <pid> 1000 5
   ```
2. Capture a heap dump for root-cause leak inspection before restarting:
   ```bash
   jmap -dump:live,format=b,file=/tmp/heapdump.hprof <pid>
   ```
3. Increase heap size (`-Xmx`) or fix the leaking object retention path in application code. Do **not** blindly mask the problem with `-XX:-UseGCOverheadLimit`.

## Source
- Reviewed from StackOverflow #1393486 (score: 972/872): https://stackoverflow.com/questions/1393486

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "oom",
  "http_code": null,
  "log_template": "jvm outofmemoryerror gc overhead limit exceeded",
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
    "value": "GC overhead limit exceeded"
  },
  "contradict": {
    "op": "contains",
    "path": "stdout",
    "value": "Java heap space"
  },
  "target": "app"
}
```
