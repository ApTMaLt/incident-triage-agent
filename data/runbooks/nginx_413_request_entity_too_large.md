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

## Source
- Reviewed from StackOverflow #18908426 (score: 212/264): https://stackoverflow.com/questions/18908426
