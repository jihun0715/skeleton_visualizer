from glob import glob
from pathlib import Path

from setuptools import find_packages, setup


PACKAGE_NAME = 'skeleton_visualizer'


def package_files(pattern: str) -> list[str]:
    """Return package-relative files matched below the package directory."""
    return [str(Path(path)) for path in glob(pattern)]


setup(
    name=PACKAGE_NAME,
    version='0.1.0',
    packages=find_packages(exclude=('test',)),
    data_files=[
        ('share/ament_index/resource_index/packages', [f'resource/{PACKAGE_NAME}']),
        (f'share/{PACKAGE_NAME}', ['package.xml']),
        (f'share/{PACKAGE_NAME}/config/profiles', package_files('config/profiles/*.yaml')),
        (f'share/{PACKAGE_NAME}/config/runtime', package_files('config/runtime/*.yaml')),
        (f'share/{PACKAGE_NAME}/launch', package_files('launch/*launch.py')),
        (f'share/{PACKAGE_NAME}/rviz', package_files('rviz/*.rviz')),
    ],
    install_requires=['setuptools', 'PyYAML', 'matplotlib'],
    zip_safe=True,
    maintainer='Jihun',
    maintainer_email='lonniean2002@gmail.com',
    description=(
        'Visualize configurable motion-capture PoseStamped topics as an RViz2 skeleton.'
    ),
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'skeleton_visualizer = skeleton_visualizer.node:main',
            'topic_activity_logger = skeleton_visualizer.topic_activity_logger:main',
        ],
    },
    python_requires='>=3.10',
)
