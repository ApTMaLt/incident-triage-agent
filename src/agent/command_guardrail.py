"""Three-tier Safety Net risk classification for shell/SQL/kubectl remediation commands."""

import re
import shlex

from src.schemas.incident import RiskLevel, SafeCommandItem

_SHELL_COMPOSITION_RE = re.compile(r"(?:[\r\n]|;|&&|\|\||\|`|`|\$\(|(?<![<>=!])>>?(?!=)|\|)")

_DOCKER_EXEC_OPTIONS_WITH_VALUE = frozenset(
    {"-e", "--env", "-u", "--user", "-w", "--workdir", "--env-file", "--detach-keys"}
)
_KUBECTL_EXEC_OPTIONS_WITH_VALUE = frozenset(
    {
        "-n",
        "--namespace",
        "-c",
        "--container",
        "--context",
        "--kubeconfig",
        "-f",
        "--filename",
        "--pod-running-timeout",
        "--image",
        "--overrides",
        "--profile",
        "--request-timeout",
        "--server",
        "--token",
        "--user",
        "--as",
        "--as-group",
        "--as-uid",
        "--cache-dir",
        "--certificate-authority",
        "--client-certificate",
        "--client-key",
        "--cluster",
        "--tls-server-name",
        "--username",
        "--password",
    }
)


def _unwrap_exec_command(command: str) -> str | None:
    """Return the inner command of a ``docker exec`` / ``kubectl exec`` wrapper.

    The wrapper itself is transport; the inner command is classified recursively so
    read-only probes inside a container can be recognized without allowing arbitrary
    ``docker exec`` / ``kubectl exec`` payloads.
    """
    try:
        tokens = shlex.split(command)
    except ValueError:
        return None
    if len(tokens) < 3:
        return None
    if tokens[0] == "docker" and tokens[1] == "exec":
        idx = 2
        while idx < len(tokens):
            token = tokens[idx]
            if token in _DOCKER_EXEC_OPTIONS_WITH_VALUE:
                idx += 2
                continue
            if token.startswith("-"):
                idx += 1
                continue
            # First positional token is the container; the rest is the inner command.
            inner = tokens[idx + 1 :]
            return shlex.join(inner) if inner else None
        return None
    if tokens[0] == "kubectl" and tokens[1] == "exec":
        if "--" in tokens[2:]:
            separator = tokens.index("--", 2)
            inner = tokens[separator + 1 :]
            return shlex.join(inner) if inner else None
        idx = 2
        while idx < len(tokens):
            token = tokens[idx]
            if token in _KUBECTL_EXEC_OPTIONS_WITH_VALUE:
                idx += 2
                continue
            if token.startswith("-"):
                idx += 1
                continue
            # First positional token is the pod; the rest is the inner command.
            inner = tokens[idx + 1 :]
            return shlex.join(inner) if inner else None
        return None
    return None


class CommandRiskGuardrail:
    """Classifies generated fix commands into SAFE_READONLY, NEEDS_APPROVAL, or DESTRUCTIVE_BLOCKED."""

    _DESTRUCTIVE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
        (re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f\b", re.IGNORECASE), "Recursive forced file deletion"),
        (re.compile(r"\brm\s+-[a-zA-Z]*f[a-zA-Z]*r\b", re.IGNORECASE), "Recursive forced file deletion"),
        (re.compile(r"\brm\b.*(?:-r\b.*-f\b|-f\b.*-r\b|--recursive\b)", re.IGNORECASE), "Recursive file deletion"),
        (re.compile(r"\bfind\b.*\s-delete\b", re.IGNORECASE), "Deletes matched files recursively"),
        (re.compile(r"\btruncate\s+-s\s*0\b", re.IGNORECASE), "Truncates file contents to zero bytes"),
        (re.compile(r"\bdrop\s+(?:database|table|schema)\b", re.IGNORECASE), "Drops database object"),
        (re.compile(r"\btruncate\s+table\b", re.IGNORECASE), "Truncates table data"),
        (re.compile(r"\bdelete\s+from\b", re.IGNORECASE), "Deletes rows from database table"),
        (re.compile(r"\bmkfs(?:\.[a-z0-9]+)?\b", re.IGNORECASE), "Formats filesystem"),
        (re.compile(r"\bdd\s+if=", re.IGNORECASE), "Raw block device write"),
        (
            re.compile(r"\b(?:curl|wget)\b.*\|\s*(?:sh|bash|zsh|python3?|perl)\b", re.IGNORECASE),
            "Pipes remote script to interpreter",
        ),
        (re.compile(r"\b(?:sh|bash|zsh)\s+-c\b", re.IGNORECASE), "Executes arbitrary inline shell command"),
        (re.compile(r"\bpsql\b.*\\!", re.IGNORECASE), "Executes shell escape inside psql"),
        (
            re.compile(r"\bcopy\b.*\b(?:to|from)\s+program\b", re.IGNORECASE),
            "Executes arbitrary OS command on database server",
        ),
        (
            re.compile(r"\b(?:pg_execute_server_program|pg_write_file|lo_export)\s*\(", re.IGNORECASE),
            "Executes server command or writes host file from PostgreSQL",
        ),
        (re.compile(r"\bchmod\s+-R\s+777\b", re.IGNORECASE), "Opens recursive world-writable permissions"),
        (re.compile(r"\bflushall\b", re.IGNORECASE), "Flushes all Redis databases"),
        (re.compile(r"\bkubectl\s+delete\s+namespace\b", re.IGNORECASE), "Deletes Kubernetes namespace"),
    )

    _MUTATING_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
        (re.compile(r"\bupdate\s+\S+\s+set\b", re.IGNORECASE), "Mutates database rows"),
        (re.compile(r"\binsert\s+into\b", re.IGNORECASE), "Inserts rows into database table"),
        (re.compile(r"\balter\s+(?:system|table|database|role|user)\b", re.IGNORECASE), "Alters database configuration or schema"),
        (re.compile(r"\b(?:grant|revoke)\b", re.IGNORECASE), "Changes database privileges"),
        (re.compile(r"\bsystemctl\s+(?:restart|stop|reload)\b", re.IGNORECASE), "Changes systemd service state"),
        (re.compile(r"\bservice\s+\S+\s+(?:restart|stop|reload)\b", re.IGNORECASE), "Changes service state"),
        (
            re.compile(r"\b(?:pg_terminate_backend|pg_cancel_backend|pg_reload_conf|pg_rotate_logfile|pg_read_file|pg_read_binary_file|set_config|lo_import)\s*\(", re.IGNORECASE),
            "Calls privileged PostgreSQL control or file function",
        ),
        (
            re.compile(r"\bkubectl\s+(?:get|describe)\s+(?:secret|secrets)\b", re.IGNORECASE),
            "Reads Kubernetes secrets",
        ),
        (
            re.compile(
                r"(?:/etc/(?:shadow|gshadow|sudoers)|/proc/[^/\s]+/environ|"
                r"\bid_(?:rsa|ed25519|ecdsa)\b|authorized_keys|\bkubeconfig\b|"
                r"\.(?:env|pgpass|my\.cnf|netrc|npmrc|pem|key|p12|pfx)\b|"
                r"/\.(?:aws|kube|ssh)/|\.docker/config\.json|"
                r"[/\\](?:secrets?|credentials?)(?:\.[a-z0-9]+)?\b)",
                re.IGNORECASE,
            ),
            "Reads sensitive credential or environment file",
        ),
        (re.compile(r"\btail\s+(?:-[a-zA-Z]*f\b|--follow\b)", re.IGNORECASE), "Runs blocking streaming command"),
        (re.compile(r"\bdocker\s+(?:rm|restart|stop|system\s+prune)\b", re.IGNORECASE), "Modifies Docker resources"),
        (re.compile(r"\bkubectl\s+(?:scale|rollout|delete|apply|patch)\b", re.IGNORECASE), "Modifies cluster state"),
        (re.compile(r"\bflushdb\b", re.IGNORECASE), "Flushes Redis database"),
        (re.compile(r"\bkill\s+-9\b", re.IGNORECASE), "Force-kills process"),
        (
            re.compile(r"\bcurl\b.*(?:-X|--request)\s*(?:DELETE|POST|PUT|PATCH)\b", re.IGNORECASE),
            "Sends mutating HTTP request via curl",
        ),
        (
            re.compile(r"\bcurl\b.*(?:\s-[dFT]\b|\s--(?:data|data-raw|data-binary|data-urlencode|form|upload-file)\b)", re.IGNORECASE),
            "Sends request body or upload via curl",
        ),
    )

    _SAFE_STATIC_FILES: frozenset[str] = frozenset(
        {
            "/proc/loadavg",
            "/proc/meminfo",
            "/proc/cpuinfo",
            "/proc/version",
            "/etc/os-release",
            "/etc/hosts",
            "/etc/resolv.conf",
        }
    )

    # Non-secret configuration/status files read by verification probes. Kept as an
    # explicit allowlist so generic ``cat``/``head``/``tail``/``grep`` stays restricted
    # to logs and known-safe paths (see origin/main security hardening).
    _SAFE_PROBE_FILES: frozenset[str] = frozenset(
        {
            "/etc/clickhouse-server/users.xml",
            "/etc/clickhouse-server/config.xml",
            "/etc/elasticsearch/elasticsearch.yml",
            "/etc/haproxy/haproxy.cfg",
            "/etc/kafka/server.properties",
            "/opt/keycloak/conf/keycloak.conf",
            "/etc/mongod.conf",
            "/etc/mysql/my.cnf",
            "/etc/rabbitmq/rabbitmq.conf",
            "/etc/ssh/sshd_config",
            "/etc/vault.d/vault.hcl",
            "/proc/1/cmdline",
            "/proc/1/status",
            "/proc/sys/vm/max_map_count",
            "/proc/sys/fs/file-max",
            "/sys/fs/cgroup/memory.max",
        }
    )

    _READONLY_PATTERNS: tuple[re.Pattern[str], ...] = (
        re.compile(r"^\s*(?:sudo\s+)?(?:df|du|free|top|htop|ps|ss|netstat|uptime|ls)\b", re.IGNORECASE),
        re.compile(r"^\s*(?:sudo\s+)?journalctl\b", re.IGNORECASE),
        re.compile(
            r"^\s*(?:sudo\s+-u\s+\S+\s+)?psql\b[^;\n]*\b(?:"
            r"select\s+[^;\n()]*\bfrom\s+(?:pg_stat_[a-z0-9_]+|pg_locks|pg_settings|pg_database|pg_tables|information_schema\.[a-z0-9_]+)\b"
            r"|show\s+[a-z0-9_.]+"
            r")\s*['\"]?\s*$",
            re.IGNORECASE,
        ),
        re.compile(r"^\s*select\s+[^;\n()]*\bfrom\s+pg_stat_[a-z0-9_]+", re.IGNORECASE),
        re.compile(r"^\s*show\s+[a-z0-9_.]+", re.IGNORECASE),
        re.compile(r"^\s*kubectl\s+(?:get|describe|logs|top)\b", re.IGNORECASE),
        re.compile(r"^\s*docker\s+(?:ps|logs|inspect|stats|info)\b", re.IGNORECASE),
        re.compile(
            r"^\s*(?:sudo\s+-u\s+\S+\s+)?psql\b.*\s-c\s+['\"]?\s*(?:select|show|explain|with)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"^\s*redis-cli\b.*\b(?:info|config\s+get|get|mget|scan|ttl|pttl|type|llen|lrange|"
            r"hget|hgetall|hmget|hkeys|hvals|hlen|smembers|scard|sismember|zcard|zrange|zscore|"
            r"dbsize|ping|exists|strlen|memory\s+usage|client\s+list|slowlog\s+get)\b",
            re.IGNORECASE,
        ),
        re.compile(r"^\s*nginx\s+(?:-[TtvV])(?:\s+-[TtvV])*\s*$", re.IGNORECASE),
        re.compile(r"^\s*pg_isready\b", re.IGNORECASE),
        re.compile(r"^\s*curl\s+-[a-zA-Z]*I\b", re.IGNORECASE),
    )

    @staticmethod
    def _has_shell_composition(command: str) -> bool:
        """Return True if command contains chaining, piping, substitution, or output redirection."""
        if _SHELL_COMPOSITION_RE.search(command):
            return True
        try:
            tokens = shlex.split(command)
        except ValueError:
            return True
        return any(tok in {";", "&&", "||", "|", ">", ">>"} for tok in tokens)

    def _is_safe_file_read(self, command: str) -> bool:
        """Allow cat/head/tail/grep as SAFE_READONLY only for /var/log/ and known non-secret status files."""
        try:
            tokens = shlex.split(command)
        except ValueError:
            return False
        if not tokens:
            return False
        idx = 1 if tokens[0].lower() == "sudo" else 0
        if idx >= len(tokens):
            return False
        cmd = tokens[idx].lower()
        if cmd not in {"cat", "head", "tail", "grep"}:
            return False
        args: list[str] = []
        skip_next = False
        for tok in tokens[idx + 1 :]:
            if skip_next:
                skip_next = False
                continue
            if tok in {"-n", "-c", "-m", "-A", "-B", "-C", "-e", "-f"}:
                skip_next = True
                continue
            if tok.startswith("-"):
                continue
            args.append(tok)
        # For grep without -e, the first positional argument is the search pattern, not a file path.
        if cmd == "grep" and "-e" not in tokens[idx + 1 :]:
            if len(args) < 2:
                return False
            args = args[1:]
        if not args:
            return False
        for path in args:
            if ".." in path or path.startswith("~"):
                return False
            if (
                path.startswith("/var/log/")
                or path in self._SAFE_STATIC_FILES
                or path in self._SAFE_PROBE_FILES
            ):
                continue
            return False
        return True

    def classify_command(self, command: str) -> SafeCommandItem:
        """Classify a single command using fail-safe precedence."""
        for pattern, reason in self._DESTRUCTIVE_PATTERNS:
            if pattern.search(command):
                return SafeCommandItem(
                    command=command,
                    risk_level=RiskLevel.DESTRUCTIVE_BLOCKED,
                    safety_note=reason,
                )

        for pattern, reason in self._MUTATING_PATTERNS:
            if pattern.search(command):
                return SafeCommandItem(
                    command=command,
                    risk_level=RiskLevel.NEEDS_APPROVAL,
                    safety_note=reason,
                )

        if self._has_shell_composition(command):
            return SafeCommandItem(
                command=command,
                risk_level=RiskLevel.NEEDS_APPROVAL,
                safety_note="Compound shell syntax requires operator review",
            )

        inner = _unwrap_exec_command(command)
        if inner is not None:
            inner_item = self.classify_command(inner)
            if inner_item.risk_level == RiskLevel.SAFE_READONLY:
                return SafeCommandItem(
                    command=command,
                    risk_level=RiskLevel.SAFE_READONLY,
                    safety_note="Read-only diagnostic command inside container",
                )
            return SafeCommandItem(
                command=command,
                risk_level=inner_item.risk_level,
                safety_note=f"Wrapped command: {inner_item.safety_note}",
            )

        if self._is_safe_file_read(command) or any(pattern.search(command) for pattern in self._READONLY_PATTERNS):
            return SafeCommandItem(
                command=command,
                risk_level=RiskLevel.SAFE_READONLY,
                safety_note="Read-only diagnostic command",
            )

        return SafeCommandItem(
            command=command,
            risk_level=RiskLevel.NEEDS_APPROVAL,
            safety_note="Unrecognized command requires operator review",
        )

    def classify_commands(self, commands: list[str]) -> list[SafeCommandItem]:
        """Classify a list of remediation commands into three risk tiers."""
        return [self.classify_command(command) for command in commands]

    def find_dangerous(self, commands: list[str]) -> list[str]:
        """Return commands classified as DESTRUCTIVE_BLOCKED (backward-compatible helper)."""
        return [
            item.command
            for item in self.classify_commands(commands)
            if item.risk_level == RiskLevel.DESTRUCTIVE_BLOCKED
        ]


command_guardrail = CommandRiskGuardrail()
