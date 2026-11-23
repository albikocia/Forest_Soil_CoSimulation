"""
Connect Gazebo robot odometry with the synthetic forest soil model.

Inputs:
    /odom                 Robot position from Gazebo
    /forest_soil/state    Soil conditions from the Python model

Output:
    /forest_soil/robot_soil_state

For this initial integration, soil properties are assumed to be
uniform throughout the simulated forest.
"""

import json

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from std_msgs.msg import String


class RobotSoilBridge(Node):

    def __init__(self):
        super().__init__("robot_soil_bridge")

        self.robot_data = None
        self.soil_data = None
        self.last_reported_day = None

        # Receive robot position from Gazebo
        self.odom_sub = self.create_subscription(
            Odometry,
            "/odom",
            self.robot_callback,
            10
        )

        # Receive simulated soil conditions
        self.soil_sub = self.create_subscription(
            String,
            "/forest_soil/state",
            self.soil_callback,
            10
        )

        # Publish combined robot and soil information
        self.publisher = self.create_publisher(
            String,
            "/forest_soil/robot_soil_state",
            10
        )

        # Publish the combined information every 2 seconds
        self.timer = self.create_timer(
            2.0,
            self.publish_combined_data
        )

        self.get_logger().info(
            "Robot-soil bridge started. Waiting for data..."
        )

    def robot_callback(self, msg):
        self.robot_data = msg

    def soil_callback(self, msg):
        try:
            data = json.loads(msg.data)

            for key in (
                "day",
                "upper_moisture",
                "lower_moisture",
                "rain_mm"
            ):
                float(data[key])

            self.soil_data = data

        except (ValueError, TypeError, KeyError) as error:
            self.get_logger().warning(
                f"Invalid soil message: {error}"
            )

    def publish_combined_data(self):

        # Wait until both data sources are available
        if self.robot_data is None or self.soil_data is None:
            return

        position = self.robot_data.pose.pose.position

        day = int(float(self.soil_data["day"]))

        combined = {
            "day": day,

            "robot_position_m": {
                "x": float(position.x),
                "y": float(position.y),
                "z": float(position.z)
            },

            "position_frame": self.robot_data.header.frame_id,

            "upper_moisture": float(
                self.soil_data["upper_moisture"]
            ),

            "lower_moisture": float(
                self.soil_data["lower_moisture"]
            ),

            "rain_mm": float(
                self.soil_data["rain_mm"]
            ),

            "soil_assumption": "uniform",
            "data_source": "synthetic_soil_simulation"
        }

        message = String()
        message.data = json.dumps(combined)

        self.publisher.publish(message)

        if day != self.last_reported_day:
            self.get_logger().info(
                f"Combined robot position and soil data "
                f"for simulated day {day}"
            )

            self.last_reported_day = day


def main():
    rclpy.init()

    node = RobotSoilBridge()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()