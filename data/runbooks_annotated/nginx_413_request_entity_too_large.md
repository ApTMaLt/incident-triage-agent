# Title: Nginx 413 Request Entity Too Large

## Symptoms
- HTTP `413 Request Entity Too Large` when uploading files or sending large POST payloads.
- Nginx error log shows `client intended to send too large body`.

## Root Cause
The request body exceeds Nginx's default `client_max_body_size` limit (`1m`).

## Remediation
1. Increase `client_max_body_size` inside `http`, `server`, or `location` in your Nginx configuration:
   ```nginx
   client_max_body_size 50M;
   ```
2. Validate configuration and reload Nginx:
   ```bash
   sudo nginx -t
   sudo systemctl reload nginx
   ```

**Execution Templates** (rendered deterministically from runtime env/probe facts; placeholders are not shell commands):

```execution-template
{
  "id": "nginx_set_max_body_size",
  "service": "nginx",
  "description": "Raise client_max_body_size in writable drop-in config",
  "command": "docker exec {container} sed -i -E \"s/client_max_body_size[[:space:]]+[0-9]+[kKmMgG]?;/client_max_body_size {max_body_size};/\" /etc/nginx/limits/body_size.conf",
  "slots": {
    "container": {"type": "container_name", "source": "env.nginx.container"},
    "max_body_size": {"type": "memory_size", "source": "env.nginx.max_body_size"}
  }
}
```

```execution-template
{
  "id": "nginx_test_config",
  "service": "nginx",
  "description": "Validate Nginx configuration",
  "command": "docker exec {container} nginx -t",
  "slots": {
    "container": {"type": "container_name", "source": "env.nginx.container"}
  }
}
```

```execution-template
{
  "id": "nginx_reload",
  "service": "nginx",
  "description": "Reload Nginx after configuration change",
  "command": "docker exec {container} nginx -s reload",
  "slots": {
    "container": {"type": "container_name", "source": "env.nginx.container"}
  }
}
```

## Source
- Reviewed from StackOverflow #18908426 (score: 212/264): https://stackoverflow.com/questions/18908426

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "request_entity_too_large",
  "http_code": 413,
  "log_template": "nginx 413 request entity too large",
  "service": "nginx"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "tail",
    "-n",
    "50",
    "/var/log/nginx/error.log"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "client intended to send too large body"
  },
  "target": "nginx"
}
```
