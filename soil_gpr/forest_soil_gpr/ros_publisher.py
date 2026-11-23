"""Optional ROS 2 bridge: replay daily synthetic soil state on a JSON topic.

Run with the ROS 2 Jazzy Python interpreter, not the project's ordinary venv.
No custom ROS message types are needed (std_msgs/String).
"""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("outputs/example/daily_summary.csv"))
    parser.add_argument("--seconds-per-day", type=float, default=2.0)
    args = parser.parse_args()
    if args.seconds_per_day <= 0:
        parser.error("--seconds-per-day must be positive")
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String

    with args.csv.open(newline="") as f:
        rows = list(csv.DictReader(f))

    class SoilPublisher(Node):
        def __init__(self):
            super().__init__("forest_soil_cosim")
            self.pub = self.create_publisher(String, "/forest_soil/state", 10)
            self.index = 0
            self.timer = self.create_timer(args.seconds_per_day, self.tick)

        def tick(self):
            if self.index >= len(rows):
                self.get_logger().info("Soil time series completed")
                self.timer.cancel()
                return
            row = rows[self.index]
            payload = {k: float(v) for k, v in row.items()}
            msg = String()
            msg.data = json.dumps(payload)
            self.pub.publish(msg)
            self.get_logger().info(f"Published synthetic soil day {row['day']}")
            self.index += 1

    rclpy.init()
    node = SoilPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
