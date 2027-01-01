# Title: Kubernetes Ingress API v1 Validation Error (Unknown Field serviceName)

## Symptoms
- `error validating data: ValidationError(Ingress.spec.rules...): unknown field "serviceName" in io.k8s.api.networking.v1.IngressBackend`

## Root Cause
Kubernetes 1.22+ removed `networking.k8s.io/v1beta1` Ingress. In `networking.k8s.io/v1`, `serviceName`/`servicePort` moved under `service.name` / `service.port.number` and `pathType` became mandatory.

## Remediation
1. Update the manifest `apiVersion` to `networking.k8s.io/v1`.
2. Migrate backend fields:
   - `spec.backend` -> `spec.defaultBackend`
   - `serviceName` -> `service.name`
   - `servicePort` -> `service.port.number` (or `service.port.name`)
   - Add explicit `pathType: Prefix` (or `Exact`).
3. Validate with dry-run:
   ```bash
   kubectl apply --dry-run=server -f ingress.yaml
   ```

## Source
- Reviewed from StackOverflow #64125048 (score: 147/300): https://stackoverflow.com/questions/64125048

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "validation_error",
  "http_code": null,
  "log_template": "kubernetes ingress v1 unknown field servicename",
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
