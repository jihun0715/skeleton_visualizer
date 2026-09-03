"""Run the ROS 2 Python style checker under colcon test."""

import importlib.util
import unittest

if importlib.util.find_spec('ament_flake8') is None:
    raise unittest.SkipTest('ament_flake8 is not installed')

from ament_flake8.main import main_with_errors
import pytest


@pytest.mark.flake8
@pytest.mark.linter
def test_flake8() -> None:
    """Check source and test files with ament_flake8."""
    return_code, errors = main_with_errors(argv=[])
    assert return_code == 0, '\n'.join(errors)
