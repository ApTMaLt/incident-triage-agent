# Title: CoreDNS Resolution Failure and SERVFAIL in Kubernetes

## Symptoms
- `dial tcp: lookup api.internal on 10.96.0.10:53: no such host`
- `i/o timeout while resolving domain`
- `;; ->>HEADER<<- opcode: QUERY, status: SERVFAIL, id: 12345`

## Root Cause
CoreDNS pods in Kubernetes cluster crashed, encountered high CPU/memory throttling, upstream forwarder DNS servers timed out, or iptables/kube-proxy DNS traffic redirection rules became desynchronized.

## Remediation
1. Verify CoreDNS pod status and logs in kube-system namespace:
```bash
kubectl get pods -n kube-system -l k8s-app=kube-dns
kubectl logs -n kube-system -l k8s-app=kube-dns --tail=100
```

2. Test DNS resolution from inside a debug container:
```bash
kubectl run -it --rm --restart=Never dns-test --image=busybox -- nslookup kubernetes.default
```

3. Scale or restart CoreDNS deployment:
```bash
kubectl rollout restart deployment/coredns -n kube-system
kubectl rollout status deployment/coredns -n kube-system
```

4. Check kube-dns Service and endpoints:
```bash
kubectl get endpoints kube-dns -n kube-system
```

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "dns_error",
  "http_code": null,
  "log_template": "coredns resolution failure servfail",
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
    "value": "nameserver"
  },
  "target": "coredns"
}
```
