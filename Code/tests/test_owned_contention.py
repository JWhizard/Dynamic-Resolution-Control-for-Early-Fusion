import subprocess
import sys
import pytest
from experiments import owned_contention_legacy as legacy


def test_cleanup_leaves_unregistered_process_alive():
    children=[subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)']) for _ in range(2)]
    try:
        legacy._owned.append(children[0]);legacy.contention_generator_kill()
        assert children[0].poll() is not None
        assert children[1].poll() is None
    finally:
        for child in children:
            if child.poll() is None:child.terminate()
            child.wait(timeout=5)


def test_gpu_intervention_requires_explicit_device_assignment(monkeypatch):
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES',raising=False)
    with pytest.raises(ValueError,match='GPU UUID'):legacy.contention_generator_launch(0,0,20)
