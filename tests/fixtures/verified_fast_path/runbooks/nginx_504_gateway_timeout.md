# Title: Nginx 504 Gateway Timeout

## Symptoms
- Service: `nginx`
- Error signature: `504 Gateway Time-out`

## Root Cause
The upstream did not respond before `proxy_read_timeout`.

## Remediation
1. Inspect upstream health.
2. Check `proxy_read_timeout`.

```bash
nginx -T
```
