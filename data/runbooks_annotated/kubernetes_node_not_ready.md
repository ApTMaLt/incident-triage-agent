# Title: Kubernetes Node Status NotReady and Kubelet Failure

## Symptoms
- `Node status is NotReady` in `kubectl get nodes`
- `Kubelet stopped posting node status`
- Pods on the node evicted or stuck in `Terminating` state.

## Root Cause
The Kubelet daemon crashed, lost connectivity to the Kubernetes API server, or encountered system resource exhaustion (DiskPressure, MemoryPressure, or PIDPressure exhaustion on the host node).

## Remediation
1. Inspect node status and system events:
```bash
kubectl describe node <node-name>
kubectl get events --field-selector reason=NodeNotReady
```

2. Check Kubelet systemd service logs on the affected node:
```bash
sudo systemctl status kubelet
sudo journalctl -u kubelet -n 100 --no-pager
```

3. Check disk space and container runtime status:
```bash
df -h /var/lib/kubelet
sudo systemctl restart containerd
sudo systemctl restart kubelet
```

4. If node was cordoned, uncordon node after recovery:
```bash
kubectl uncordon <node-name>
```

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "node_not_ready",
  "http_code": null,
  "log_template": "kubernetes node status notready kubelet failure",
  "service": "kubernetes"
}
```

```verification-probe
{
  "adapter": "kubernetes_exec",
  "argv": [
    "cat",
    "/proc/1/status"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "app"
}
```
