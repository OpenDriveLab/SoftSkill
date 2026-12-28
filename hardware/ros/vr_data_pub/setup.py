from glob import glob

from setuptools import find_packages, setup

package_name = "vr_data_pub"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="empty",
    maintainer_email="empty",
    description="VR controller TCP relay for ROS 2",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "vr_data_pub = vr_data_pub.vr_data_pub_long_connect:main",
            "vr_data_distributer = vr_data_pub.vr_data_distributer:main",
        ],
    },
)
