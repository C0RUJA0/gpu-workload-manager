# GPU Workload Manager

A web panel that identifies every local NVIDIA GPU at startup, displays connected OCR worker GPUs, detects running containers, services and scripts, and schedules registered batch jobs on available local GPUs. The existing two-K80 Ollama embedding router remains available.

The **Reidentify GPUs** button is the only way to change the detected local or remote GPU list after startup. Utilization, memory, temperature and worker online status continue to refresh automatically for the GPUs already identified. A newly attached GPU or connected PC is not added until the button is pressed or the service restarts.

The **Add app/script** menu lists only processes currently reported by `nvidia-smi` as using a local GPU, then associates each process with its Docker container, systemd service or Python/shell script when possible. GPU memory use is shown for each detection. Adding one records it for monitoring; the manager does not alter or restart a process discovered this way. A script path can also be added manually when it is inside an allowed directory; this is explicitly separate from GPU detection. Only jobs explicitly defined by the server administrator in `jobs.json` can be executed from the queue. Remote OCR workers are shown for visibility; this manager does not launch arbitrary commands on those PCs.

## Current scheduling rules

- Interactive voice and embeddings are registered by default. Priority is editable from 1 to 100 in the web panel.
- Short embedding requests can use either Ollama backend. GPU 1 is skipped while voice activity is detected, when it has insufficient memory, or when a managed batch script is running there. Failed GPU 1 requests fall back to GPU 0.
- Batch scripts are defined by the server administrator in `jobs.json`, then queued from the web panel. Higher priority queued scripts start first on any locally identified GPU with sufficient free memory. Set an optional `gpus` array in the job definition to restrict its GPU indexes. GPU 1 does not start a batch script whose priority is lower than or equal to voice priority.
- Running CUDA processes are **never killed, paused or moved**. Priorities control new work; a long running batch job can still delay a later voice request. Keep voice priority high unless this is acceptable.
- Only software built for the K80's CUDA compute capability 3.7 can use these GPUs. CPU tasks and incompatible CUDA builds cannot be accelerated by the scheduler.

## Install

Requires Linux, Python 3.10+, `nvidia-smi` and a working NVIDIA driver. For the optional embedding router, two [ollama37](https://github.com/dogkeeper886/ollama37) instances must be pinned separately to GPU 0 and GPU 1 and expose the same embedding model on local ports 11435 and 11436. The voice service may share GPU 1 if enough VRAM remains. Keep the manager endpoint on a trusted internal interface.

```bash
mkdir -p /var/lib/k80-workload-manager
cp manager.py index.html /var/lib/k80-workload-manager/
K80_MANAGER_HOME=/var/lib/k80-workload-manager K80_MANAGER_HOST=127.0.0.1 python3 /var/lib/k80-workload-manager/manager.py
```

Set `K80_GPU0_PORT`, `K80_GPU1_PORT`, and `K80_MANAGER_PORT` if your Ollama ports differ. Configure your embedding client to use the manager URL instead of GPU 0 directly. The manager forwards the regular Ollama API, including `/api/embed`, `/api/embeddings`, `/api/tags`, and other paths. Only embedding calls are balanced; other Ollama calls use GPU 0.

The web panel is at `/`. It and `/api/manager/*` require `X-ProArte-Role: admin`; deploy it behind an authenticated reverse proxy that **removes any client supplied copy** of that header and inserts its own role value. `/health` and Ollama API paths are intended for internal clients and must not be exposed publicly.

For a batch script, copy `jobs.example.json` to `jobs.json` in the manager home and replace the example with absolute executable commands. HTTP clients can queue registered commands but cannot supply commands. Batch jobs inherit `CUDA_VISIBLE_DEVICES` and `NVIDIA_VISIBLE_DEVICES` for the selected GPU. Their output is kept in `logs/`. Priority changes persist in `state.json`; monitored apps persist in `tracked.json`. Add each job's required dependencies to the host or its launcher script. `GPU_MANAGER_SCRIPT_ROOTS` changes the comma-separated directories allowed for manual script registration. `GPU_MANAGER_WORKER_DB` points to the optional OCR worker SQLite database.

## Limits

The queue is kept in memory. Restarting the manager loses waiting jobs; running jobs are not interrupted, but their status is no longer tracked by the restarted manager. The manager does not change or override system wide Docker GPU assignments. For workloads other than Ollama and registered batch scripts, add an adapter or launcher that uses this queue.

## License

Source available under the [PolyForm Noncommercial License 1.0.0](LICENSE.md), matching the distributed RAGFlow OCR project. Commercial use is not permitted without a separate license. This is not an OSI approved open source license.
