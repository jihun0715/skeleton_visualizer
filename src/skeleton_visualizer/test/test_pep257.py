"""Run the ROS 2 Python docstring checker under colcon test."""

import importlib.util
import unittest

if importlib.util.find_spec('ament_pep257') is None:
    raise unittest.SkipTest('ament_pep257 is not installed')

from ament_pep257.main import main
import pytest


@pytest.mark.linter
@pytest.mark.pep257
def test_pep257() -> None:
    """Check package source for PEP 257 docstring issues."""
    assert main(argv=['skeleton_visualizer']) == 0
