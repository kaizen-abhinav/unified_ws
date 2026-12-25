from setuptools import find_packages, setup

package_name = "lka_control"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="abhinav",
    maintainer_email="abhinav@todo.todo",
    description=(
        "Stanley LKA controller, Longitudinal PID Arbiter, "
        "Radar Fuzzy AEB, and Autonomous Lane Change"
    ),
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "stanley_controller = lka_control.stanley_controller:main",
            "longitudinal_arbiter = lka_control.longitudinal_arbiter:main",
            "gt_lane_publisher = lka_control.gt_lane_publisher:main",
            "radar_aeb_node = lka_control.radar_aeb_node:main",
            "lane_change_manager = lka_control.lane_change_manager:main",
            "obstacle_spawner = lka_control.obstacle_spawner:main",
            "control_suite_node = lka_control.control_suite_node:main",
        ],
    },
)
