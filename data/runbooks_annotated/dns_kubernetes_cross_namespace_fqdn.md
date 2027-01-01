# Title: Kubernetes Cross-Namespace DNS Resolution Failure (Nginx)

## Symptoms
- Nginx or application pod fails to resolve a Kubernetes Service running in a different namespace.

## Root Cause
Short service names only search the pod's own namespace via `/etc/resolv.conf` (`search <ns>.svc.cluster.local ...`). Cross-namespace calls require the FQDN.

## Remediation
1. Inspect DNS configuration inside the failing pod:
   ```bash
   kubectl exec -n <namespace> <pod> -- cat /etc/resolv.conf
   ```
2. Update the upstream hostname to the full cluster FQDN:
   ```text
   <service-name>.<target-namespace>.svc.cluster.local
   ```
3. Confirm CoreDNS resolves the FQDN from inside the pod.

## Source
- Reviewed from StackOverflow #40682677 (score: 18/39): https://stackoverflow.com/questions/40682677

```incident-fingerprint
{
  "config_key": null,
  "dependency": "kubernetes",
  "error_class": "dns_error",
  "http_code": null,
  "log_template": "kubernetes cross-namespace dns resolution failure",
  "service": "dns"
}
```

```verification-probe
{
  "adapter": "kubernetes_exec",
  "argv": [
    "cat",
    "/etc/resolv.conf"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "search"
  },
  "target": "app"
}
```
