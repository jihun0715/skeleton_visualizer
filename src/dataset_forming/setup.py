from setuptools import find_packages, setup


setup(
    name='dataset_forming',
    version='0.1.0',
    packages=find_packages(exclude=('test',)),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/dataset_forming']),
        ('share/dataset_forming', ['package.xml', 'README.md']),
        ('share/dataset_forming/config', ['config/default.json']),
    ],
    install_requires=['setuptools', 'numpy>=1.23', 'rosbags>=0.10.11,<0.12'],
    zip_safe=True,
    maintainer='Jihun',
    maintainer_email='lonniean2002@gmail.com',
    description='Offline four-IMU and mocap ROS 2 bag to NPZ dataset conversion.',
    license='MIT',
    python_requires='>=3.10',
    entry_points={'console_scripts': ['form_dataset = dataset_forming.cli:main']},
)
