from importlib.metadata import version

import aftershock
from aftershock.api.main import app


def test_package_imports_with_a_version():
    assert aftershock.__version__ == version("aftershock") == app.version


def test_publisher_credit():
    assert app.contact["name"] == aftershock.__publisher__ == "Jayram Mule"
