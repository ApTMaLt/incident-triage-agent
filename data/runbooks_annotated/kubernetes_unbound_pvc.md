# Title: Kubernetes Pod Has Unbound PersistentVolumeClaims

## Symptoms
- Pod stuck in `Pending` state.
- Events show: `pod has unbound immediate PersistentVolumeClaims`.

## Root Cause
The `PersistentVolumeClaim` (PVC) cannot bind to any available `PersistentVolume` (PV) because no PV matches the requested size/access mode or the referenced `StorageClass` lacks a working dynamic provisioner.

## Remediation
1. Inspect PVC, PV, and StorageClass state in the target namespace:
   ```bash
   kubectl get pvc,pv,sc -n <namespace>
   kubectl describe pvc <pvc-name> -n <namespace>
   ```
2. Verify the provisioner logs or ensure a matching `PersistentVolume` exists with capacity >= requested size and identical `accessModes` and `storageClassName`.
3. If running on a local cluster without dynamic provisioning, define an explicit static `PersistentVolume` matching the claim or set `storageClassName: ""`.

## Source
- Reviewed from StackOverflow #52668938 (score: 182/177): https://stackoverflow.com/questions/52668938

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "unbound_pvc",
  "http_code": null,
  "log_template": "kubernetes pod has unbound persistentvolumeclaims",
  "service": "kubernetes"
}
```

```verification-probe
{
  "adapter": "prometheus",
  "confirm": {
    "op": ">",
    "path": "value",
    "value": 0
  },
  "query": "kube_persistentvolumeclaim_status_phase{phase=\"Pending\"}"
}
```
