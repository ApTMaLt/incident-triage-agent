# Title: Git Refusing to Merge Unrelated Histories

## Symptoms
- `fatal: refusing to merge unrelated histories` during `git pull` or `git merge`.

## Root Cause
The local branch and remote branch share no common ancestor commit (e.g. repository initialized separately locally and on GitHub).

## Remediation
1. Confirm you intend to combine the two commit trees.
2. Fetch and merge with the explicit override flag:
   ```bash
   git pull origin main --allow-unrelated-histories
   ```
3. Resolve any file conflicts, commit the merge, and push.

## Source
- Reviewed from StackOverflow #38255655 (score: 155/321): https://stackoverflow.com/questions/38255655

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "unrelated_histories",
  "http_code": null,
  "log_template": "git refusing to merge unrelated histories",
  "service": "git"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "ls",
    "-la",
    "/app/.git"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "HEAD"
  },
  "target": "app"
}
```
