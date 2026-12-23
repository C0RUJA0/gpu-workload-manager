import importlib.util
import pathlib
import tempfile
import time
import unittest


SOURCE = pathlib.Path(__file__).resolve().parents[1] / "manager.py"
SPEC = importlib.util.spec_from_file_location("k80_manager", SOURCE)
manager = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(manager)


class SchedulingTests(unittest.TestCase):
    def setUp(self):
        manager.gpu_metrics = [{"util": 0, "free_mb": 10000}, {"util": 0, "free_mb": 7000}]
        manager.sample_time = time.monotonic()
        manager.voice_busy_until = 0
        manager.active[:] = [0, 0]
        manager.requests[:] = [0, 0]
        manager.running.clear()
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


if __name__ == "__main__":
    unittest.main()
