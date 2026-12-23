#!/usr/bin/env python3
"""GPU inventory and workload manager with an optional dual-K80 Ollama router.

The manager never kills or suspends an existing CUDA process. It schedules new
work and gives interactive services priority over background requests.
"""

from __future__ import annotations

import http.client
import hashlib
import json
import os
import re
import signal
import sqlite3
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(os.environ.get("K80_MANAGER_HOME", "/var/lib/k80-workload-manager"))
STATE = ROOT / "state.json"
HTML = Path(__file__).with_name("index.html")
JOBS = ROOT / "jobs.json"
TRACKED = ROOT / "tracked.json"
WORKER_DB = Path(os.environ.get("GPU_MANAGER_WORKER_DB", "/mnt/homelab-data/apps/distributed-ragflow-ocr/data/queue.db"))
HOST = os.environ.get("K80_MANAGER_HOST", "127.0.0.1")
PORT = int(os.environ.get("K80_MANAGER_PORT", "11437"))
BACKENDS = [("127.0.0.1", int(os.environ.get("K80_GPU0_PORT", "11435"))),
            ("127.0.0.1", int(os.environ.get("K80_GPU1_PORT", "11436")))]
EMBED_PATHS = {"/api/embed", "/api/embeddings", "/v1/embeddings"}
DEFAULTS = {
    "voice": {"name": "Voz do Open WebUI", "priority": 100, "kind": "interactive"},
    "embedding": {"name": "Embeddings do RAGFlow", "priority": 70, "kind": "service"},
}
mutex = threading.RLock()
priorities = {key: item["priority"] for key, item in DEFAULTS.items()}
active = [0, 0]
requests = [0, 0]
gpu_metrics: list[dict] = []
gpu_inventory: set[int] = set()
remote_inventory: set[str] = set()
last_embed_on_gpu1 = 0.0
voice_busy_until = 0.0
sample_time = 0.0
queue: list[dict] = []
running: dict[int, tuple[subprocess.Popen, dict]] = {}
history: list[dict] = []
discovery_cache: dict = {"at": 0.0, "items": []}


def read_tracked() -> dict[str, dict]:
    try:
        raw = json.loads(TRACKED.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {key: value for key, value in raw.items()
            if isinstance(key, str) and isinstance(value, dict)} if isinstance(raw, dict) else {}


def save_tracked(items: dict[str, dict]) -> None:
    TRACKED.parent.mkdir(parents=True, exist_ok=True)
    temp = TRACKED.with_suffix(".tmp")
    temp.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, TRACKED)


def candidate(kind: str, source: str, name: str) -> dict:
    key = hashlib.sha256(f"{kind}:{source}".encode()).hexdigest()[:16]
    return {"id": key, "kind": kind, "source": source, "name": name[:100]}


def discover() -> list[dict]:
    """Discover only processes reported by NVIDIA as current GPU users."""
    now = time.monotonic()
    with mutex:
        if now - discovery_cache["at"] < 5:
            return list(discovery_cache["items"])
        gpu_by_uuid = {row["uuid"]: row["index"] for row in gpu_metrics if "uuid" in row}
    found: dict[str, dict] = {}
    try:
        gpu_lines = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
             "--format=csv,noheader,nounits"], capture_output=True, text=True,
            timeout=4, check=True).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        gpu_lines = []
    try:
        docker_lines = subprocess.run(
            ["docker", "ps", "--no-trunc", "--format", "{{.ID}}\t{{.Names}}\t{{.Image}}"],
            capture_output=True, text=True, timeout=4, check=True).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        docker_lines = []
    containers = {}
    for line in docker_lines:
        parts = line.split("\t", 2)
        if len(parts) == 3 and re.fullmatch(r"[0-9a-f]{64}", parts[0]):
            containers[parts[0]] = (parts[1], parts[2])
    for line in gpu_lines:
        parts = [field.strip() for field in line.split(",", 3)]
        if len(parts) != 4 or parts[0] not in gpu_by_uuid:
            continue
        try:
            pid = int(parts[1])
        except ValueError:
            continue
        try:
            used_mb = int(parts[3])
        except ValueError:
            used_mb = 0
        proc = Path("/proc") / str(pid)
        try:
            cgroup = (proc / "cgroup").read_text(errors="replace")
        except OSError:
            cgroup = ""
        container_match = re.search(r"docker[-/]([0-9a-f]{64})(?:\.scope|/|$)", cgroup)
        if container_match and container_match.group(1) in containers:
            name, image = containers[container_match.group(1)]
            item = candidate("container", name, name)
            detail = image
        else:
            unit_match = re.search(r"/([\w@.-]+\.service)(?:/|$)", cgroup)
            try:
                args = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")[:5]
            except OSError:
                args = []
            script = next((arg for arg in args if arg.startswith("/") and
                           arg.endswith((".py", ".sh"))), None)
            if script:
                item = candidate("script", script, Path(script).name)
                detail = str(Path(script).parent)
            elif unit_match:
                unit = unit_match.group(1)
                item = candidate("service", unit, unit.removesuffix(".service"))
                detail = "Serviço systemd"
            else:
                process = parts[2] or "processo"
                item = candidate("process", process, Path(process).name)
                detail = "Processo em GPU"
        existing = found.get(item["id"])
        if existing:
            existing["gpus"].add(gpu_by_uuid[parts[0]])
            existing["gpu_memory_mb"] += used_mb
        else:
            item["gpus"] = {gpu_by_uuid[parts[0]]}
            item["gpu_memory_mb"] = used_mb
            item["detail"] = detail[:100]
            found[item["id"]] = item
    items = []
    for item in found.values():
        item["gpus"] = sorted(item["gpus"])
        items.append(item)
    items.sort(key=lambda x: (x["kind"], x["name"].casefold()))
    with mutex:
        discovery_cache.update(at=now, items=items)
    return items


def read_remote_gpus() -> list[dict]:
    try:
        with sqlite3.connect(f"file:{WORKER_DB}?mode=ro", uri=True, timeout=1) as db:
            rows = db.execute("SELECT id,last_seen,gpu_name,gpu_memory_mb,backend FROM workers").fetchall()
    except (OSError, sqlite3.Error):
        return []
    now = int(time.time())
    return [{"node": row[0], "name": row[2], "total_mb": row[3],
             "online": now - row[1] < 60, "backend": row[4]}
            for row in rows if row[2]]


def remote_gpus() -> list[dict]:
    """Refresh known workers but never discover a new GPU implicitly."""
    with mutex:
        known = set(remote_inventory)
    return [item for item in read_remote_gpus() if item["node"] in known]


def registered_jobs() -> dict[str, dict]:
    """Commands are installed by the server admin, never supplied by HTTP."""
    try:
        raw = json.loads(JOBS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    result = {}
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        key, command = item.get("id"), item.get("command")
        if not isinstance(key, str) or not re.fullmatch(r"[a-z0-9-]{1,48}", key):
            continue
        if key in DEFAULTS or not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command):
            continue
        if not command[0].startswith("/"):
            continue
        try:
            min_free = max(512, int(item.get("min_free_mb", 1024)))
            default_priority = max(1, min(100, int(item.get("priority", 50))))
        except (TypeError, ValueError):
            continue
        allowed = item.get("gpus")
        if allowed is not None and (not isinstance(allowed, list) or
                                    not all(type(gpu) is int and gpu >= 0 for gpu in allowed)):
            continue
        result[key] = {"id": key, "name": str(item.get("name", key))[:80],
                       "kind": "batch", "command": command,
                       "min_free_mb": min_free, "default_priority": default_priority,
                       "gpus": allowed}
    return result


def job_loop() -> None:
    while True:
        with mutex:
            for gpu, (process, item) in list(running.items()):
                code = process.poll()
                if code is not None:
                    item.update(status="completed" if code == 0 else "failed", exit_code=code,
                                finished_at=int(time.time()))
                    history.insert(0, item)
                    del history[30:]
                    del running[gpu]
            jobs = registered_jobs()
            queue.sort(key=lambda item: (-priorities.get(item["id"], jobs.get(item["id"], {}).get("default_priority", 50)), item["queued_at"]))
            for metric in gpu_metrics:
                gpu = metric["index"]
                if gpu in running or not queue or time.monotonic() - sample_time >= 4:
                    continue
                if not metric.get("online", True) or metric.get("util") is None or metric["util"] >= 20 or (gpu == 1 and time.monotonic() < voice_busy_until):
                    continue
                for item in queue[:]:
                    job = jobs.get(item["id"])
                    if job is None:
                        queue.remove(item)
                        continue
                    if job["gpus"] is not None and gpu not in job["gpus"]:
                        continue
                    if metric.get("free_mb", 0) < job["min_free_mb"]:
                        continue
                    job_priority = priorities.get(item["id"], job["default_priority"])
                    if gpu == 1 and priorities["voice"] >= job_priority:
                        # Long CUDA jobs cannot be safely preempted for a voice call.
                        continue
                    log_dir = ROOT / "logs"
                    log_dir.mkdir(parents=True, exist_ok=True)
                    log = open(log_dir / f"{item['id']}-{item['queued_at']}.log", "ab")
                    env = os.environ.copy()
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                    env["NVIDIA_VISIBLE_DEVICES"] = str(gpu)
                    try:
                        proc = subprocess.Popen(job["command"], cwd=ROOT, env=env,
                                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                                start_new_session=True)
                    except OSError:
                        log.close()
                        item.update(status="failed", exit_code=-1, finished_at=int(time.time()))
                        history.insert(0, item)
                        queue.remove(item)
                        continue
                    log.close()
                    item.update(status="running", gpu=gpu, started_at=int(time.time()))
                    running[gpu] = (proc, item)
                    queue.remove(item)
                    break
        time.sleep(2)


def load_priorities() -> None:
    try:
        values = json.loads(STATE.read_text(encoding="utf-8"))
        for key in list(priorities) + list(registered_jobs()) + list(read_tracked()):
            value = values.get(key)
            if type(value) is int and 1 <= value <= 100:
                priorities[key] = value
    except (OSError, ValueError):
        pass


def save_priorities() -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(priorities, indent=2), encoding="utf-8")
    os.replace(temporary, STATE)


def read_gpu_metrics() -> list[dict]:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,uuid,utilization.gpu,memory.used,memory.free,memory.total,temperature.gpu",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=4, check=True)
    rows = []
    for line in proc.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 8:
            continue
        rows.append({"index": int(fields[0]), "name": fields[1], "uuid": fields[2],
                     "util": int(fields[3]), "used_mb": int(fields[4]),
                     "free_mb": int(fields[5]), "total_mb": int(fields[6]), "temp_c": int(fields[7])})
    return rows


def reidentify_gpus() -> list[dict]:
    """Only startup and the explicit admin button may change the GPU roster."""
    global gpu_metrics, sample_time
    rows = read_gpu_metrics()
    remotes = read_remote_gpus()
    with mutex:
        gpu_inventory.clear()
        gpu_inventory.update(row["index"] for row in rows)
        remote_inventory.clear()
        remote_inventory.update(item["node"] for item in remotes)
        gpu_metrics = rows
        sample_time = time.monotonic() if rows else 0.0
    return rows


def update_gpu_metrics(rows: list[dict], now: float) -> None:
    global gpu_metrics, voice_busy_until, sample_time
    observed = {row["index"]: row for row in rows}
    with mutex:
        gpu_metrics = [observed.get(old["index"], {**old, "util": None})
                       for old in gpu_metrics]
        for row in gpu_metrics:
            row["online"] = row["index"] in observed
        sample_time = now if gpu_metrics else 0.0
        gpu1 = next((row for row in gpu_metrics if row["index"] == 1), None)
        if gpu1 and gpu1.get("util") is not None and gpu1["util"] >= 15 and active[1] == 0 and now - last_embed_on_gpu1 > 2:
            voice_busy_until = now + 8


def sample_gpus() -> None:
    global sample_time
    while True:
        try:
            update_gpu_metrics(read_gpu_metrics(), time.monotonic())
        except (OSError, ValueError, subprocess.SubprocessError):
            with mutex:
                sample_time = 0.0
        time.sleep(1)


def select_embedding_gpu() -> int:
    """Use GPU 1 only when it is healthy and voice has priority headroom."""
    with mutex:
        now = time.monotonic()
        gpu1 = next((row for row in gpu_metrics if row["index"] == 1), {})
        healthy = now - sample_time < 4 and gpu1.get("online", True) and gpu1.get("free_mb", 0) >= 1024
        voice_priority = priorities["voice"] >= priorities["embedding"]
        if not healthy or active[1] or 1 in running or (voice_priority and now < voice_busy_until):
            return 0
        if voice_priority and gpu1.get("util", 100) >= 15:
            return 0
        if 0 in running:
            return 1
        return 1 if requests[1] <= requests[0] else 0


def snapshot() -> dict:
    jobs = registered_jobs()
    tracked = read_tracked()
    detected = discover()
    detected_by_id = {item["id"]: item for item in detected}
    remote = remote_gpus()
    with mutex:
        gpu1 = next((row for row in gpu_metrics if row["index"] == 1), {})
        return {"gpus": gpu_metrics, "active": active[:], "requests": requests[:],
                "voice_busy": time.monotonic() < voice_busy_until,
                "workloads": [{"id": key, **item, "priority": priorities[key]}
                              for key, item in DEFAULTS.items()] +
                             [{"id": key, "name": item["name"], "kind": "batch",
                               "priority": priorities.get(key, item["default_priority"]),
                               "gpus": item["gpus"]}
                              for key, item in jobs.items()] +
                             [{"id": key, **item, "kind": "observed", "detected": key in detected_by_id,
                               "gpus": detected_by_id.get(key, {}).get("gpus", []),
                               "gpu_memory_mb": detected_by_id.get(key, {}).get("gpu_memory_mb", 0),
                               "priority": priorities.get(key, 50)} for key, item in tracked.items()],
                "discoveries": [item for item in detected if item["id"] not in tracked],
                "remote_gpus": remote,
                "queue": [{key: value for key, value in item.items() if key != "command"}
                          for item in queue],
                "running_jobs": [item for _, item in running.values()],
                "history": history[:10],
                "gpu1_available": time.monotonic() - sample_time < 4 and
                                  gpu1.get("free_mb", 0) >= 1024}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def reply(self, code: int, data: bytes, mime: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def admin(self) -> bool:
        return self.headers.get("X-ProArte-Role") == "admin"

    def do_GET(self) -> None:
        if self.path == "/health":
            return self.reply(200, b"ok", "text/plain")
        if self.path.startswith(("/api/", "/v1/")) and not self.path.startswith("/api/manager/"):
            return self.proxy(b"")
        if not self.admin():
            return self.reply(403, b'{"error":"admin only"}')
        if self.path in ("/", "/index.html"):
            return self.reply(200, HTML.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/manager/status":
            return self.reply(200, json.dumps(snapshot()).encode())
        return self.reply(404, b'{"error":"not found"}')

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 16 * 1024 * 1024 or length < 0:
            return self.reply(413, b'{"error":"request too large"}')
        body = self.rfile.read(length)
        if self.path.startswith(("/api/", "/v1/")) and not self.path.startswith("/api/manager/"):
            return self.proxy(body)
        if not self.admin() or self.headers.get("X-Requested-With") != "ProArteLab":
            return self.reply(403, b'{"error":"admin only"}')
        if self.path == "/api/manager/gpus/reidentify":
            try:
                reidentify_gpus()
            except (OSError, ValueError, subprocess.SubprocessError):
                return self.reply(503, b'{"error":"nvidia-smi unavailable"}')
            return self.reply(200, json.dumps(snapshot()).encode())
        if self.path == "/api/manager/discoveries/add":
            try:
                key = json.loads(body)["id"]
                item = next(item for item in discover() if item["id"] == key)
            except (ValueError, KeyError, TypeError, StopIteration):
                return self.reply(400, b'{"error":"unknown detection"}')
            with mutex:
                tracked = read_tracked()
                tracked[key] = {field: item[field] for field in ("name", "kind", "source")}
                save_tracked(tracked)
                priorities.setdefault(key, 50)
                save_priorities()
            return self.reply(200, json.dumps(snapshot()).encode())
        if self.path == "/api/manager/discoveries/manual":
            try:
                source = Path(json.loads(body)["path"]).resolve(strict=True)
                roots = [Path(root).resolve() for root in os.environ.get(
                    "GPU_MANAGER_SCRIPT_ROOTS", "/mnt/homelab-data/apps,/home/proartelab").split(",")]
                if not source.is_file() or source.suffix not in (".py", ".sh") or not any(
                    source.is_relative_to(root) for root in roots):
                    raise ValueError
            except (OSError, ValueError, KeyError, TypeError):
                return self.reply(400, b'{"error":"script path not allowed"}')
            item = candidate("script", str(source), source.name)
            with mutex:
                tracked = read_tracked()
                tracked[item["id"]] = {field: item[field] for field in ("name", "kind", "source")}
                save_tracked(tracked)
                priorities.setdefault(item["id"], 50)
                save_priorities()
            return self.reply(200, json.dumps(snapshot()).encode())
        if self.path == "/api/manager/tracked/remove":
            try:
                key = json.loads(body)["id"]
            except (ValueError, KeyError, TypeError):
                return self.reply(400, b'{"error":"id required"}')
            with mutex:
                tracked = read_tracked()
                if key not in tracked:
                    return self.reply(404, b'{"error":"not tracked"}')
                del tracked[key]
                save_tracked(tracked)
                priorities.pop(key, None)
                save_priorities()
            return self.reply(200, json.dumps(snapshot()).encode())
        parts = self.path.strip("/").split("/")
        jobs = registered_jobs()
        if len(parts) != 4 or parts[:2] != ["api", "manager"] or (parts[2] not in priorities and parts[2] not in jobs):
            return self.reply(404, b'{"error":"unknown workload"}')
        if parts[3] == "enqueue" and parts[2] in jobs:
            with mutex:
                if len(queue) >= 100:
                    return self.reply(429, b'{"error":"queue full"}')
                queue.append({"id": parts[2], "queued_at": int(time.time()), "status": "queued"})
            return self.reply(202, json.dumps(snapshot()).encode())
        if parts[3] != "priority":
            return self.reply(404, b'{"error":"not found"}')
        try:
            value = json.loads(body)["priority"]
            if type(value) is not int or not 1 <= value <= 100:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return self.reply(400, b'{"error":"priority must be 1-100"}')
        with mutex:
            priorities[parts[2]] = value
            save_priorities()
        return self.reply(200, json.dumps(snapshot()).encode())

    def proxy(self, body: bytes) -> None:
        global last_embed_on_gpu1
        path = self.path.split("?", 1)[0]
        choice = select_embedding_gpu() if path in EMBED_PATHS else 0
        with mutex:
            active[choice] += 1
            requests[choice] += 1
        try:
            for index in ([choice, 0] if choice == 1 else [0]):
                try:
                    conn = http.client.HTTPConnection(*BACKENDS[index], timeout=180)
                    conn.request(self.command, self.path, body if self.command == "POST" else None,
                                 {"Content-Type": self.headers.get("Content-Type", "application/json")})
                    upstream = conn.getresponse()
                    data = upstream.read()
                    if index == 1 and upstream.status >= 500:
                        raise OSError("GPU 1 returned HTTP error")
                    self.reply(upstream.status, data, upstream.getheader("Content-Type", "application/json"))
                    conn.close()
                    return
                except (OSError, http.client.HTTPException):
                    if index == 0:
                        self.reply(502, b'{"error":"Ollama unavailable"}')
                        return
            self.reply(502, b'{"error":"Ollama unavailable"}')
        finally:
            with mutex:
                active[choice] -= 1
                if choice == 1:
                    last_embed_on_gpu1 = time.monotonic()

    def log_message(self, fmt: str, *args: object) -> None:
        # No prompts, paths or credentials in service logs.
        pass


class DrainingHTTPServer(ThreadingHTTPServer):
    daemon_threads = False


if __name__ == "__main__":
    load_priorities()
    try:
        reidentify_gpus()
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    threading.Thread(target=sample_gpus, daemon=True).start()
    threading.Thread(target=job_loop, daemon=True).start()
    server = DrainingHTTPServer((HOST, PORT), Handler)
    def stop(_signum, _frame):
        # Let active proxy requests finish before systemd stops the process.
        threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, stop)
    try:
        server.serve_forever(poll_interval=0.1)
    finally:
        server.server_close()
