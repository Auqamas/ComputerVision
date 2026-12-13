import os
from tempfile import TemporaryDirectory


def pytest_configure(config):
    """Keep simulated tests away from the operator's database and evidence."""
    config.sop_test_data = TemporaryDirectory(prefix="kitchen-sop-tests-")
    config.sop_previous_data = os.environ.get("KITCHEN_SOP_DATA_DIR")
    os.environ["KITCHEN_SOP_DATA_DIR"] = config.sop_test_data.name


def pytest_unconfigure(config):
    if config.sop_previous_data is None:
        os.environ.pop("KITCHEN_SOP_DATA_DIR", None)
    else:
        os.environ["KITCHEN_SOP_DATA_DIR"] = config.sop_previous_data
    config.sop_test_data.cleanup()
