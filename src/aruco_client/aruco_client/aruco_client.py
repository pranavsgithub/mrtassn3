import sys
import cv2

import rclpy
from rclpy.node import Node

from cv_bridge import CvBridge
from sensor_msgs.msg import Image

from aruco_interfaces.srv import DetectAruco


class ArucoClient(Node):

    def __init__(self, video_path):
        super().__init__('aruco_client')

        self.bridge = CvBridge()

        self.client = self.create_client(
            DetectAruco,
            'detect_aruco'
        )

        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for detect_aruco service...')

        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video file: {video_path}")


    def run(self):
        frame_count = 0

        while rclpy.ok():
            ret, frame = self.cap.read()
            if not ret:
                break

            frame_count += 1

            request = DetectAruco.Request()
            request.image = self.bridge.cv2_to_imgmsg(
                frame,
                encoding='bgr8'
            )

            future = self.client.call_async(request)
            rclpy.spin_until_future_complete(self, future)

            response = future.result()
            self.print_detections(frame_count, response)

        self.cap.release()


    def print_detections(self, frame_count, response):
        detections = response.detections

        if len(detections.ids) == 0:
            print(f"[Frame {frame_count}] No ArUco markers detected")
            return

        print(f"\n[Frame {frame_count}]")

        for i, marker_id in enumerate(detections.ids):
            bbox = detections.bounding_boxes[i].corners

            print(f"  ID: {marker_id}")
            print(f"  Bounding box: {bbox}")


def main():
    rclpy.init()

    if len(sys.argv) != 2:
        print("Usage: ros2 run aruco_client aruco_client <video_path>")
        return

    video_path = sys.argv[1]

    node = ArucoClient(video_path)
    node.run()

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
