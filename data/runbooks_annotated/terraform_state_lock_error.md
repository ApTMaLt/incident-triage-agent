# Title: Terraform Error Acquiring the State Lock

## Symptoms
- `Error acquiring the state lock: ConditionalCheckFailedException` (with a `Lock Info` ID).

## Root Cause
A previous Terraform run crashed or was canceled mid-execution, leaving a stale state lock in the remote backend (S3 + DynamoDB, GCS, or Consul).

## Remediation
1. **Confirm no active CI/CD pipeline or engineer is currently running Terraform against this state.**
2. Copy the `ID` from the `Lock Info` block in the error output.
3. Release the stale lock explicitly:
   ```bash
   terraform force-unlock <LOCK_ID>
   ```
4. Re-run `terraform plan` to confirm the state is clean.

## Source
- Reviewed from StackOverflow #62189825 (score: 225/178): https://stackoverflow.com/questions/62189825

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "state_lock",
  "http_code": null,
  "log_template": "terraform error acquiring the state lock",
  "service": "terraform"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ls",
    "-la",
    "/app/.terraform"
  ],
  "confirm": {
    "op": "exists",
    "path": "stdout"
  },
  "target": "app"
}
```
