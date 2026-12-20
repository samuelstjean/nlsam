import pytest


def pytest_configure(config: pytest.Config) -> None:
    # Registered here rather than in pyproject.toml, so it also works when testing the installed package (pytest --pyargs nlsam)
    config.addinivalue_line('markers', 'slow: full runs of the command line script, deselect with -m "not slow"')
