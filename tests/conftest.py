import pytest
import torch


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: large-shape tests (run with -m slow)")


def pytest_collection_modifyitems(config, items):
    if not torch.cuda.is_available():
        skip = pytest.mark.skip(reason="CUDA device required")
        for item in items:
            item.add_marker(skip)
