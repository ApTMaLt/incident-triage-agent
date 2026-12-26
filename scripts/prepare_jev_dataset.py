"""Collects Loghub system logs, StackExchange near-miss questions, and runbook positives for SRE-Jev."""

import json
import re
import time
from pathlib import Path

import httpx

from src.core.config import settings

LOGHUB_BASE = "https://raw.githubusercontent.com/logpai/loghub/master"
LOGHUB_DATASETS = [
    ("Linux", "Linux/Linux_2k.log"),
    ("Apache", "Apache/Apache_2k.log"),
    ("Zookeeper", "Zookeeper/Zookeeper_2k.log"),
    ("OpenStack", "OpenStack/OpenStack_2k.log"),
    ("HDFS", "HDFS/HDFS_2k.log"),
    ("BGL", "BGL/BGL_2k.log"),
    ("Hadoop", "Hadoop/Hadoop_2k.log"),
    ("Proxifier", "Proxifier/Proxifier_2k.log"),
    ("SSH", "SSH/SSH_2k.log"),
    ("Mac", "Mac/Mac_2k.log"),
    ("HPC", "HPC/HPC_2k.log"),
]

STACK_TAGS = [
    ("postgresql", "postgresql"),
    ("kafka", "apache-kafka"),
    ("redis", "redis"),
    ("nginx", "nginx"),
    ("docker", "docker"),
    ("kubernetes", "kubernetes"),
    ("elasticsearch", "elasticsearch"),
    ("clickhouse", "clickhouse"),
    ("mongodb", "mongodb"),
    ("rabbitmq", "rabbitmq"),
    ("keycloak", "keycloak"),
    ("vault", "hashicorp-vault"),
    ("consul", "consul"),
    ("zookeeper", "apache-zookeeper"),
    ("airflow", "airflow"),
    ("etcd", "etcd"),
]

# Keywords that belong to our existing 22 runbooks — skip them from StackOverflow negatives
# so we don't accidentally label genuine positives as label=0.
_KNOWN_RUNBOOK_KEYWORDS = (
    "remaining connection slots",
    "max.poll.interval.ms",
    "commitfailedexception",
    "java heap space",
    "502 bad gateway",
    "no space left on device",
    "overlay2",
    "scheduler heartbeat",
    "oom command not allowed",
    "maxmemory",
    "circuitbreakerexception",
    "readonly replica",
    "vault is sealed",
    "raft leader",
    "session expired",
    "database space exceeded",
    "crashloopbackoff",
    "imagepullbackoff",
    "certificate has expired",
    "lock wait timeout",
    "memory alarm",
    "too many open files",
    "jwks",
)

_NOISE_PREFIXES = (
    "2026-12-26 10:12:34.123 ERROR [worker-1] ",
    "2026-12-26T08:45:01Z CRITICAL prod-node-03 ",
    "ERROR ",
    "FATAL: ",
    "",
)

_SECTION_RE = re.compile(r"^##\s+(.+)$", re.MULTILINE)


def download_loghub(target_dir: Path, max_per_source: int = 80) -> list[dict]:
    """Download Loghub 2k sample logs and sample diverse noisy lines as OOD negatives."""
    target_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        for name, rel_path in LOGHUB_DATASETS:
            local_file = target_dir / f"{name}_2k.log"
            if not local_file.exists():
                url = f"{LOGHUB_BASE}/{rel_path}"
                try:
                    resp = client.get(url)
                    if resp.status_code == 200 and resp.text.strip():
                        local_file.write_text(resp.text, encoding="utf-8", errors="ignore")
                        print(f"[loghub] downloaded {name}: {len(resp.text)} bytes")
                    else:
                        print(f"[loghub] skipped {name}: HTTP {resp.status_code}")
                        continue
                except httpx.HTTPError as exc:
                    print(f"[loghub] error {name}: {exc}")
                    continue

            lines = [
                line.strip()
                for line in local_file.read_text(encoding="utf-8", errors="ignore").splitlines()
                if len(line.strip()) >= 20
            ]
            # Pick evenly spaced lines plus prioritize error/warn lines for hard OOD negatives
            err_lines = [
                line
                for line in lines
                if any(tok in line.lower() for tok in ("error", "fail", "warn", "timeout", "refused", "exception"))
            ]
            pool = err_lines if len(err_lines) >= max_per_source else lines
            step = max(1, len(pool) // max_per_source)
            sampled = pool[::step][:max_per_source]
            for line in sampled:
                if any(kw in line.lower() for kw in _KNOWN_RUNBOOK_KEYWORDS):
                    continue
                records.append(
                    {
                        "log": line[:400],
                        "service": name.lower(),
                        "label": 0,
                        "source": f"loghub:{name}",
                        "kind": "ood_log",
                    }
                )
    return records


def fetch_stackexchange_nearmiss(target_file: Path, pagesize: int = 35) -> list[dict]:
    """Fetch near-miss questions from StackExchange API across our stack tags."""
    if target_file.exists():
        cached = json.loads(target_file.read_text(encoding="utf-8"))
        if len(cached) >= 100:
            print(f"[stackexchange] using cached {len(cached)} questions from {target_file}")
            return cached

    records: list[dict] = []
    with httpx.Client(timeout=20.0) as client:
        for service, tag in STACK_TAGS:
            try:
                resp = client.get(
                    "https://api.stackexchange.com/2.3/questions",
                    params={
                        "order": "desc",
                        "sort": "votes",
                        "tagged": tag,
                        "site": "stackoverflow",
                        "pagesize": pagesize,
                        "filter": "default",
                    },
                )
                if resp.status_code != 200:
                    print(f"[stackexchange] {tag}: HTTP {resp.status_code}")
                    continue
                data = resp.json()
                items = data.get("items") or []
                kept = 0
                for item in items:
                    title = str(item.get("title") or "").strip()
                    if len(title) < 15:
                        continue
                    title_low = title.lower()
                    if any(kw in title_low for kw in _KNOWN_RUNBOOK_KEYWORDS):
                        continue
                    records.append(
                        {
                            "log": title,
                            "service": service,
                            "label": 0,
                            "source": f"stackoverflow:{tag}",
                            "kind": "near_miss",
                        }
                    )
                    kept += 1
                print(f"[stackexchange] {tag}: kept {kept}/{len(items)}")
                backoff = float(data.get("backoff") or 0)
                time.sleep(max(0.25, backoff))
            except httpx.HTTPError as exc:
                print(f"[stackexchange] error {tag}: {exc}")

    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return records


def build_runbook_positives(runbooks_dir: Path) -> list[dict]:
    """Generate diverse positive samples directly from the 22 runbook markdown files."""
    records: list[dict] = []
    for path in sorted(runbooks_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        service = path.stem.split("_")[0].lower()
        title = ""
        for line in text.splitlines():
            if line.startswith("# "):
                title = line.removeprefix("# ").replace("Title:", "").strip()
                break

        candidates: list[str] = []
        if title:
            candidates.append(title)
            candidates.append(f"{service} {title}")

        sections = _SECTION_RE.split(text)
        for idx in range(1, len(sections) - 1, 2):
            heading = sections[idx].lower()
            body = sections[idx + 1]
            if any(key in heading for key in ("symptom", "overview", "root cause", "description")):
                for raw_line in body.splitlines():
                    cleaned = raw_line.strip().lstrip("-*0123456789.) ").replace("`", "").strip()
                    if 18 <= len(cleaned) <= 220 and not cleaned.startswith("#") and not cleaned.startswith("```"):
                        candidates.append(cleaned)

        unique_candidates = list(dict.fromkeys(candidates))[:12]
        for idx, cand in enumerate(unique_candidates):
            prefix = _NOISE_PREFIXES[idx % len(_NOISE_PREFIXES)]
            records.append(
                {
                    "log": f"{prefix}{cand}",
                    "service": service,
                    "expected_source": path.name,
                    "label": 1,
                    "source": f"runbook:{path.name}",
                    "kind": "runbook_positive",
                }
            )

        # Generic RU wrappers and typo perturbations (strictly from runbook title/service; never touches benchmark_cases.json)
        if title:
            ru_variants = [
                f"Ошибка в сервисе {service}: {title}",
                f"Сбой {service}, проблема: {title}",
                f"Алерт по {service}: {title}",
                f"Инцидент в проде ({service}) — {title}",
                f"Сервис {service} упал с ошибкой: {title}",
                f"Диагностика сбоя {service}: {title}",
            ]
            for ru_text in ru_variants:
                records.append(
                    {
                        "log": ru_text,
                        "service": service,
                        "expected_source": path.name,
                        "label": 1,
                        "source": f"runbook_ru:{path.name}",
                        "kind": "runbook_positive_ru",
                    }
                )
            # Single transposition typo and single dropped character on distinct long words
            words = title.split()
            for word_idx, word in enumerate(words):
                if len(word) >= 6 and word.isalpha():
                    typo_word = word[:2] + word[3] + word[2] + word[4:]
                    transposed = words.copy()
                    transposed[word_idx] = typo_word
                    records.append(
                        {
                            "log": f"{service} {' '.join(transposed)}",
                            "service": service,
                            "expected_source": path.name,
                            "label": 1,
                            "source": f"runbook_typo:{path.name}",
                            "kind": "runbook_positive_typo",
                        }
                    )
                    dropped = words.copy()
                    dropped[word_idx] = word[:3] + word[4:]
                    records.append(
                        {
                            "log": f"ERROR {service}: {' '.join(dropped)}",
                            "service": service,
                            "expected_source": path.name,
                            "label": 1,
                            "source": f"runbook_typo_drop:{path.name}",
                            "kind": "runbook_positive_typo",
                        }
                    )
                    break
    return records


def main() -> None:
    """Build combined training pool JSONL without touching data/benchmark_cases.json."""
    external_dir = Path(settings.project_root) / "data" / "external"
    loghub_records = download_loghub(external_dir / "loghub", max_per_source=50)
    so_records = fetch_stackexchange_nearmiss(external_dir / "stackoverflow_nearmiss.json", pagesize=35)
    pos_records = build_runbook_positives(Path(settings.runbooks_dir))

    combined = pos_records + loghub_records + so_records
    out_path = external_dir / "jev_training_pool.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in combined:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"Saved {len(combined)} samples to {out_path} | "
        f"pos={len(pos_records)}, loghub_ood={len(loghub_records)}, so_nearmiss={len(so_records)}"
    )


if __name__ == "__main__":
    main()
