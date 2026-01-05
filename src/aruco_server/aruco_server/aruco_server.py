import rclpy
from rclpy.node import Node

import cv2
from cv_bridge import CvBridge

from sensor_msgs.msg import Image

from aruco_interfaces.srv import DetectAruco
from aruco_interfaces.msg import ArucoDetections, BoundingBox


class ArucoServer(Node):

    def __init__(self):
        super().__init__('aruco_server')

        self.bridge = CvBridge()

        self.aruco_dict = cv2.aruco.getPredefinedDictionary(
            cv2.aruco.DICT_4X4_50
        )

        self.parameters = cv2.aruco.DetectorParameters_create()

        self.service = self.create_service(
            DetectAruco,
            'detect_aruco',
            self.handle_request
        )


    def handle_request(self, request, response):
        cv_image = self.bridge.imgmsg_to_cv2(
            request.image,
            desired_encoding='bgr8'
        )

        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)

        corners, ids, _ = cv2.aruco.detectMarkers(
            gray,
            self.aruco_dict,
            parameters=self.parameters
        )

        detections = ArucoDetections()

        if ids is None:
            response.detections = detections
            return response

        for i in range(len(ids)):
            marker_id = int(ids[i][0])
            marker_corners = corners[i][0]

            bbox = BoundingBox()
            bbox.corners = []

            for corner in marker_corners:
                bbox.corners.append(int(corner[0]))
                bbox.corners.append(int(corner[1]))

            detections.ids.append(marker_id)
            detections.bounding_boxes.append(bbox)

        response.detections = detections
        return response


def main():
    rclpy.init()
    node = ArucoServer()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

