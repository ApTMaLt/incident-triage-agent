# Title: Git Detached HEAD Recovery

## Symptoms
- `You are in 'detached HEAD' state` and new commits are not attached to any named branch.

## Root Cause
`HEAD` points directly to a commit SHA, tag, or remote ref instead of a local branch.

## Remediation
1. Preserve any commits made in detached HEAD by creating a branch at `HEAD`:
   ```bash
   git branch recovery-branch
   ```
2. Switch back to your target branch and merge/cherry-pick if needed:
   ```bash
   git switch main
   ```

## Source
- Reviewed from StackOverflow #10228760 (score: 2205/3151): https://stackoverflow.com/questions/10228760

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "detached_head",
  "http_code": null,
  "log_template": "git detached head state",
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
