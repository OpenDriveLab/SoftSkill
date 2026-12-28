import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from std_msgs.msg import String

# Match VRInputManager and vr_socket_server for burst traffic at 60+ Hz.
_VR_DATA_QOS = QoSProfile(depth=100)

_TOPIC_NAMES = [
    "/time_stamp1",
    "/vr_left_side_button",
    "/vr_right_side_button",
    "/vr_left_front_button",
    "/vr_right_front_button",
    "/left_arm/vr_pose",
    "/right_arm/vr_pose",
    "/vr_x_button",
    "/vr_a_button",
    "/vr_y_button",
    "/vr_b_button",
]


class VRDataDistributor(Node):
    def __init__(self):
        super().__init__("vr_data_distributor")

        self.subscription = self.create_subscription(
            String,
            "/vr_raw_data",
            self.listener_callback,
            _VR_DATA_QOS,
        )

        self.publisher_dict = {
            topic_name: self.create_publisher(String, topic_name, _VR_DATA_QOS) for topic_name in _TOPIC_NAMES
        }
        self._warned_part_count = False

    def listener_callback(self, msg):
        parts = msg.data.split(";")
        expected = len(_TOPIC_NAMES)
        if len(parts) < expected:
            if not self._warned_part_count:
                self.get_logger().warning(
                    f"VR raw message has {len(parts)} fields, expected {expected}; "
                    "dropping malformed packets until format matches."
                )
                self._warned_part_count = True
            return

        for topic_name, part in zip(_TOPIC_NAMES, parts):
            new_msg = String()
            new_msg.data = part.strip()
            self.publisher_dict[topic_name].publish(new_msg)


def main(args=None):
    rclpy.init(args=args)

    vr_data_distributor = VRDataDistributor()

    try:
        rclpy.spin(vr_data_distributor)
    except KeyboardInterrupt:
        pass

    vr_data_distributor.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
