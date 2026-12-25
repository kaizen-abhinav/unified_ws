import os
from glob import glob
from setuptools import find_packages, setup

package_name = "lka_perception"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="abhinav",
    maintainer_email="abhinav@todo.todo",
    description=(
        "ResNet-34 UFLDv2 Lane Perception, IPM Polynomial Bridge, "
        "and RT-DETR-R18 Transformer Detector"
    ),
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "lane_perception_node = lka_perception.lane_perception_node:main",
            "rtdetr_detector_node = lka_perception.rtdetr_detector_node:main",
            "unified_perception_node = lka_perception.unified_perception_node:main",
        ],
    },
)
