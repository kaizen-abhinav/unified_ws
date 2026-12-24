import os
from glob import glob
from setuptools import find_packages, setup

package_name = "lka_bringup"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.json")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="abhinav",
    maintainer_email="abhinav@todo.todo",
    description="CARLA simulation bringup and camera stream viewer",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "benchmark_logger = lka_bringup.benchmark_logger_node:main",
            "urban_traffic_spawner = lka_bringup.urban_traffic_spawner:main",
            "camera_viewer = lka_bringup.camera_viewer:main",
            "sim_ticker = lka_bringup.sim_ticker:main",
        ],
    },
)
