import socket
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from std_msgs.msg import String

# Match VRInputManager subscription depth for high-rate pose bursts.
_VR_DATA_QOS = QoSProfile(depth=100)


class VrSocketServer(Node):
    def __init__(self):
        super().__init__("vr_socket_server")
        self.publisher_ = self.create_publisher(String, "/vr_raw_data", _VR_DATA_QOS)
        self.declare_parameter("server_port", 8000)
        self.server_port = self.get_parameter("server_port").get_parameter_value().integer_value
        self.local_ip = self.get_local_ip()
        self.server_thread = None
        self.server_running = False
        self.server_socket = None
        self.active_connections = []

    def get_local_ip(self):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("8.8.8.8", 80))
                return s.getsockname()[0]
        except Exception:
            try:
                return socket.gethostbyname(socket.gethostname())
            except Exception:
                return "127.0.0.1"

    def start_server(self, host="0.0.0.0", port=8000):
        self.server_running = True
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            except AttributeError:
                pass
            self.server_socket.settimeout(1.0)
            self.server_socket.bind((host, port))
            self.server_socket.listen()
            self.get_logger().info(f"Server is listening on {host}:{port}")
            self.get_logger().info(f"This computer's IP address is {self.local_ip}:{port}")
            while self.server_running:
                try:
                    conn, addr = self.server_socket.accept()
                    self.get_logger().info(f"Connected by {addr}")
                    conn.settimeout(5.0)
                    self.active_connections.append(conn)
                    client_thread = threading.Thread(
                        target=self.handle_client,
                        args=(conn, addr),
                        daemon=True,
                    )
                    client_thread.start()
                except socket.timeout:
                    continue
                except Exception as e:
                    if self.server_running:
                        self.get_logger().warning(f"Error accepting connection: {e}")
        finally:
            if self.server_socket:
                self.server_socket.close()
                self.server_socket = None

    def handle_client(self, conn, addr):
        buffer = ""
        try:
            while self.server_running:
                data = conn.recv(4096)
                if not data:
                    self.get_logger().info(f"Client {addr} disconnected.")
                    break
                buffer += data.decode("utf-8")
                while "\n" in buffer:
                    index = buffer.index("\n") + 1
                    decoded_data = buffer[:index].strip()
                    buffer = buffer[index:]
                    if not decoded_data:
                        continue
                    msg = String()
                    msg.data = decoded_data
                    self.publisher_.publish(msg)
        finally:
            if conn in self.active_connections:
                self.active_connections.remove(conn)
            conn.close()

    def start_server_thread(self):
        self.server_thread = threading.Thread(target=self.start_server, args=("0.0.0.0", self.server_port))
        self.server_thread.daemon = True
        self.server_thread.start()

    def stop_server(self):
        self.server_running = False

        for conn in self.active_connections[:]:
            try:
                conn.close()
            except Exception:
                pass
        self.active_connections.clear()

        if self.server_socket:
            try:
                self.server_socket.close()
            except Exception:
                pass
            self.server_socket = None

        if self.server_thread:
            self.server_thread.join(timeout=3.0)
            if self.server_thread.is_alive():
                self.get_logger().warn("Server thread did not stop gracefully")

        self.get_logger().info("Server stopped.")


def main(args=None):
    rclpy.init(args=args)
    vr_socket_server = VrSocketServer()
    vr_socket_server.start_server_thread()

    try:
        rclpy.spin(vr_socket_server)
    except KeyboardInterrupt:
        vr_socket_server.get_logger().info("KeyboardInterrupt caught. Stopping server...")
    finally:
        vr_socket_server.stop_server()
        vr_socket_server.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
