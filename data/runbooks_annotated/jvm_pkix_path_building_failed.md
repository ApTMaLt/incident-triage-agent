# Title: JVM PKIX Path Building Failed (TLS Truststore)

## Symptoms
- `sun.security.validator.ValidatorException: PKIX path building failed: unable to find valid certification path to requested target`

## Root Cause
The target HTTPS endpoint presents a certificate signed by an internal/private CA or missing intermediate chain that is not present in the JVM's `cacerts` truststore.

## Remediation
1. Inspect the remote server's TLS certificate chain:
   ```bash
   openssl s_client -showcerts -connect <host>:443 </dev/null
   ```
2. Import the verified root/intermediate CA certificate into the JVM truststore (or configure a custom `-Djavax.net.ssl.trustStore`):
   ```bash
   keytool -importcert -alias <alias> -file <ca.crt> -keystore "$JAVA_HOME/lib/security/cacerts"
   ```
3. Restart the JVM service so the updated truststore is loaded.

## Source
- Reviewed from StackOverflow #21076179 (score: 1020/1235): https://stackoverflow.com/questions/21076179

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "ssl_error",
  "http_code": null,
  "log_template": "jvm pkix path building failed unable to find valid certification path",
  "service": "jvm"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ls",
    "-la",
    "/usr/lib/jvm"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "app"
}
```
