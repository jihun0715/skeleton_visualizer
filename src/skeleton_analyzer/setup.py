from setuptools import find_packages, setup


setup(
    name='skeleton_analyzer',
    version='0.1.0',
    packages=find_packages(exclude=('test',)),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/skeleton_analyzer']),
        ('share/skeleton_analyzer', ['package.xml', 'README.md']),
        ('share/skeleton_analyzer/config', ['config/analyzer.yaml']),
    ],
    install_requires=['setuptools', 'PyYAML', 'numpy', 'matplotlib'],
    zip_safe=True,
    maintainer='Jihun',
    maintainer_email='lonniean2002@gmail.com',
    description='Offline skeleton topic continuity and dropout location analysis.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={'console_scripts': ['analyze = skeleton_analyzer.cli:main']},
    python_requires='>=3.10',
)
