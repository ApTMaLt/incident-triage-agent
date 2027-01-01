# Title: Keycloak Invalid Parameter redirect_uri on OIDC Logout

## Symptoms
- `Invalid parameter: redirect_uri` when calling `/realms/<realm>/protocol/openid-connect/logout`.

## Root Cause
Keycloak 18+ replaced the legacy `redirect_uri` logout parameter with standard OIDC `post_logout_redirect_uri` (plus `id_token_hint` or `client_id`) for security and CSRF protection.

## Remediation
1. Update the client logout URL to use `post_logout_redirect_uri` and `id_token_hint` (or `client_id`).
2. Register the exact logout callback URL under **Valid post logout redirect URIs** in the Keycloak client settings.
3. Upgrade legacy `keycloak-js` / Node.js adapters to match the server version.

## Source
- Reviewed from StackOverflow #71984843 (score: 14/21): https://stackoverflow.com/questions/71984843

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "invalid_redirect_uri_logout",
  "http_code": null,
  "log_template": "keycloak invalid parameter redirect_uri on oidc logout",
  "service": "keycloak"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "cat",
    "/opt/keycloak/conf/keycloak.conf"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "hostname"
  },
  "target": "keycloak"
}
```
