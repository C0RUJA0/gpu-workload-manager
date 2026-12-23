import importlib.util
import pathlib
import tempfile
import time
import unittest
from unittest.mock import patch


SOURCE = pathlib.Path(__file__).resolve().parents[1] / "manager.py"
SPEC = importlib.util.spec_from_file_location("k80_manager", SOURCE)
manager = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(manager)


class SchedulingTests(unittest.TestCase):
    def setUp(self):
        manager.gpu_metrics = [{"index": 0, "util": 0, "free_mb": 10000},
                               {"index": 1, "util": 0, "free_mb": 7000}]
        manager.sample_time = time.monotonic()
        manager.voice_busy_until = 0
        manager.active[:] = [0, 0]
        manager.requests[:] = [0, 0]
        manager.running.clear()
        manager.remote_inventory.clear()
        manager.priorities.update(voice=100, embedding=70)

    def test_spare_gpu_accepts_embedding(self):
        self.assertEqual(manager.select_embedding_gpu(), 1)

    def test_voice_activity_reserves_gpu_one(self):
        manager.voice_busy_until = time.monotonic() + 8
        self.assertEqual(manager.select_embedding_gpu(), 0)

    def test_insufficient_gpu_one_memory_falls_back(self):
        manager.gpu_metrics[1]["free_mb"] = 300
        self.assertEqual(manager.select_embedding_gpu(), 0)

    def test_only_admin_registered_commands_are_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            old = manager.JOBS
            manager.JOBS = pathlib.Path(directory) / "jobs.json"
            manager.JOBS.write_text('[{"id":"ok","command":["/usr/bin/true"]},'
                                    '{"id":"unsafe","command":["sh","-c","whoami"]}]')
            try:
                self.assertEqual(list(manager.registered_jobs()), ["ok"])
            finally:
                manager.JOBS = old

    def test_gpu_inventory_changes_only_on_explicit_rescan(self):
        manager.gpu_metrics = [{"index": 0, "name": "K80", "util": 0, "free_mb": 10000}]
        manager.update_gpu_metrics([
            {"index": 0, "name": "K80", "util": 20, "free_mb": 9000},
            {"index": 2, "name": "New GPU", "util": 0, "free_mb": 8000},
        ], time.monotonic())
        self.assertEqual([gpu["index"] for gpu in manager.gpu_metrics], [0])
        self.assertEqual(manager.gpu_metrics[0]["util"], 20)

    def test_manual_reidentification_accepts_more_than_two_gpus(self):
        devices = [{"index": i, "name": f"GPU {i}", "util": 0, "free_mb": 8000}
                   for i in range(3)]
        with patch.object(manager, "read_gpu_metrics", return_value=devices):
            result = manager.reidentify_gpus()
        self.assertEqual(len(result), 3)
        self.assertEqual([gpu["index"] for gpu in manager.gpu_metrics], [0, 1, 2])

    def test_new_remote_gpu_waits_for_manual_reidentification(self):
        devices = [{"node": "existing", "name": "RTX 3050"},
                   {"node": "new", "name": "RTX 4060"}]
        manager.remote_inventory.add("existing")
        with patch.object(manager, "read_remote_gpus", return_value=devices):
            self.assertEqual([gpu["node"] for gpu in manager.remote_gpus()], ["existing"])
            with patch.object(manager, "read_gpu_metrics", return_value=[]):
                manager.reidentify_gpus()
            self.assertEqual([gpu["node"] for gpu in manager.remote_gpus()], ["existing", "new"])

    def test_discovery_excludes_apps_without_gpu_processes(self):
        manager.gpu_metrics = [{"index": 0, "uuid": "GPU-test"}]
        manager.discovery_cache["at"] = 0
        def run(command, **_):
            output = "" if command[0] == "nvidia-smi" else "a" * 64 + "\tunrelated-app\tunrelated-image\n"
            return type("Result", (), {"stdout": output})()
        with patch.object(manager.subprocess, "run", side_effect=run):
            self.assertEqual(manager.discover(), [])


if __name__ == "__main__":
    unittest.main()
