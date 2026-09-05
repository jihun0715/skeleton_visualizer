from glob import glob
from pathlib import Path

from setuptools import find_packages, setup


PACKAGE_NAME = 'imu_visualizer'


def package_files(pattern: str) -> list[str]:
    """Return package-relative files matched below the package directory."""
    return [str(Path(path)) for path in glob(pattern)]


setup(
    name=PACKAGE_NAME,
    version='0.1.0',
    packages=find_packages(exclude=('test',)),
    data_files=[
        ('share/ament_index/resource_index/packages', [f'resource/{PACKAGE_NAME}']),
        (f'share/{PACKAGE_NAME}', ['package.xml', 'plugin.xml']),
        (f'share/{PACKAGE_NAME}/config/profiles', package_files('config/profiles/*.yaml')),
        (f'share/{PACKAGE_NAME}/config/runtime', package_files('config/runtime/*.yaml')),
        (f'share/{PACKAGE_NAME}/launch', package_files('launch/*launch.py')),
    ],
    install_requires=['setuptools', 'PyYAML'],
    zip_safe=True,
    maintainer='Jihun',
    maintainer_email='lonniean2002@gmail.com',
    description='Show configurable EBIMU plots in one tabbed rqt window.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'topic_readiness = imu_visualizer.topic_readiness:main',
        ],
    },
    python_requires='>=3.10',
)
