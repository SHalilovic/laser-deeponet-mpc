import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]          # repository root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch.set_default_dtype(torch.float64)


def pytest_addoption(parser):
    parser.addoption("--device", default="cpu", help="device for the solver tests (cpu, cuda, cuda:1)")


@pytest.fixture(scope="session")
def device(request):
    d = request.config.getoption("--device")
    if d.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return d
