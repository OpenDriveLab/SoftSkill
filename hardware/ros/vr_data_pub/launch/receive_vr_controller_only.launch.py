from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():

    return LaunchDescription(
        [
            Node(
                package="vr_data_pub",
                executable="vr_data_pub",
                parameters=[{"server_port": 8018}],
                name="vr_socket_server",
            ),
            Node(
                package="vr_data_pub",
                executable="vr_data_distributer",
                name="vr_data_distributor",
            ),
        ]
    )
