"""ROS2 node: record the robot path driven in Gazebo to a CSV file for the soil model.

    ros2 run ... or simply:  python3 record_robot_path.py --ros-args -p odom_topic:=/odom -p out:=robot_route.csv

Writes x, y (world frame) every ``min_step`` metres of travel; use the file as
traffic.route in config.yaml (every recorded pass compacts the wheel tracks).
"""
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node


class PathRecorder(Node):
    def __init__(self):
        super().__init__("record_robot_path")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("out", "robot_route.csv")
        self.declare_parameter("min_step", 0.2)
        self.out = open(self.get_parameter("out").value, "w")
        self.out.write("x,y\n")
        self.step = float(self.get_parameter("min_step").value)
        self.last = None
        self.create_subscription(Odometry, self.get_parameter("odom_topic").value, self.on_odom, 10)

    def on_odom(self, msg):
        x, y = msg.pose.pose.position.x, msg.pose.pose.position.y
        if self.last is None or math.hypot(x - self.last[0], y - self.last[1]) >= self.step:
            self.out.write(f"{x:.3f},{y:.3f}\n")
            self.out.flush()
            self.last = (x, y)


def main():
    rclpy.init()
    node = PathRecorder()
    try:
        rclpy.spin(node)
    finally:
        node.out.close()
        node.destroy_node()


if __name__ == "__main__":
    main()
