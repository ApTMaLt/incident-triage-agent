# Title: XFS No Space Left on Device (32-bit Inode Exhaustion)

## Symptoms
- `No space left on device` on an XFS filesystem even though `df -h` shows plenty of free disk space.

## Root Cause
On large XFS volumes mounted without `inode64`, inode allocation is restricted to the lower 1 TB region; when that region fills, file creation fails despite free data blocks.

## Remediation
1. Verify free blocks and inode usage:
   ```bash
   df -h
   df -i
   ```
2. Confirm mount options for the XFS partition:
   ```bash
   mount | grep xfs
   ```
3. Remount with `inode64` (and persist it in `/etc/fstab`):
   ```bash
   sudo mount -o remount,inode64 /dev/<device>
   ```

## Source
- Reviewed from StackOverflow #26036190 (score: 8/9): https://stackoverflow.com/questions/26036190

```incident-fingerprint
{
  "config_key": null,
  "dependency": null,
  "error_class": "disk_full",
  "http_code": null,
  "log_template": "xfs no space left on device 32-bit inode exhaustion",
  "service": "linux"
}
```

```verification-probe
{
  "adapter": "docker_exec",
  "argv": [
    "df",
    "-i"
  ],
  "confirm": {
    "op": "contains",
    "path": "stdout",
    "value": "Inodes"
  },
  "target": "app"
}
```
