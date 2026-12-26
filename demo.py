#!/usr/bin/env python

import datetime
import logging
import pathlib
from typing import Optional

import cv2
import numpy as np
import yacs.config

from gaze_estimation import GazeEstimationMethod, GazeEstimator
from gaze_estimation.gaze_estimator.common import (Face, FacePartsName,
                                                   Visualizer)
from gaze_estimation.utils import load_config
import os
from PIL import Image
# os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Demo:
    QUIT_KEYS = {27, ord('q')}

    def __init__(self, config: yacs.config.CfgNode):
        self.config = config
        self.gaze_estimator = GazeEstimator(config)  # 视线估计，实际上包括了面部关键点识别、头部姿态归一化和视线估计
        self.visualizer = Visualizer(self.gaze_estimator.camera)

        # self.cap = self._create_capture()
        self.output_dir = self._create_output_dir()
        self.writer = self._create_video_writer()  # 是否保存视频，保存的话需要在config文件中设置输出路径

        self.stop = False
        self.show_bbox = self.config.demo.show_bbox
        self.show_head_pose = self.config.demo.show_head_pose
        self.show_landmarks = self.config.demo.show_landmarks
        self.show_normalized_image = self.config.demo.show_normalized_image
        self.show_template_model = self.config.demo.show_template_model
        self.show_gaze_vector = True
        self.primary_face: Optional[Face] = None

    # def run(self):
    #     while True:
    #         if self.config.demo.display_on_screen:
    #             self._wait_key()
    #             if self.stop:
    #                 break
    #
    #         ok, frame = self.cap.read()
    #         if not ok:
    #             break
    #
    #         # 首先对图像frame去畸变，相机参数在data/clib/sample_params.yaml
    #         undistorted = cv2.undistort(
    #             frame, self.gaze_estimator.camera.camera_matrix,
    #             self.gaze_estimator.camera.dist_coefficients)
    #
    #         self.visualizer.set_image(frame.copy())  #######设置画图的区域
    #         faces = self.gaze_estimator.detect_faces(undistorted)
    #         for face in faces:
    #             self.gaze_estimator.estimate_gaze(undistorted, face)   # 估计视线方向，face.gaze_vector()是原始相机坐标系中的视线方向
    #             self._draw_face_bbox(face)  # true
    #             self._draw_head_pose(face)
    #             self._draw_landmarks(face)  # true
    #             self._draw_face_template_model(face)  # false
    #             self._draw_gaze_vector(face)
    #             self._display_normalized_image(face)
    #
    #         if self.config.demo.use_camera:
    #             self.visualizer.image = self.visualizer.image[:, ::-1]
    #         if self.writer: # 是否保存视频，保存的话需要在config文件中设置输出路径
    #             self.writer.write(self.visualizer.image)
    #         if self.config.demo.display_on_screen:
    #             cv2.imshow('frame', self.visualizer.image)
    #         # return self.visualizer.image
    #     self.cap.release()
    #     if self.writer:
    #         self.writer.release()

    def _undistort_frame(self, frame, camera_matrix, dist_coefficients, calibration_size):
        """将原始标定内参换算到当前帧，并同步去畸变后的相机坐标系。"""
        height, width = frame.shape[:2]
        intrinsics = np.array(camera_matrix, dtype=float, copy=True)
        if calibration_size is not None:
            # 同一视场下的图像缩放只改变像素内参，畸变系数不随尺寸缩放。
            calibration_width, calibration_height = calibration_size
            intrinsics[0] *= width / calibration_width
            intrinsics[1] *= height / calibration_height

        distortion = np.asarray(dist_coefficients, dtype=float)
        undistorted = cv2.undistort(frame, intrinsics, distortion, newCameraMatrix=intrinsics)

        # PnP、归一化和绘图共享此对象。去畸变后的像素不能再次应用镜头畸变。
        camera = self.gaze_estimator.camera
        camera.width, camera.height = width, height
        camera.camera_matrix = intrinsics
        camera.dist_coefficients = np.zeros_like(distortion)
        return undistorted

    def run(self, frame, camera_matrix, dist_coefficients, calibration_size=None):
        """未提供标定尺寸时，传入的内参应已对应当前帧的分辨率。"""
        undistorted = self._undistort_frame(
            frame, camera_matrix, dist_coefficients, calibration_size)
        self.visualizer.set_image(undistorted.copy())
        faces = self.gaze_estimator.detect_faces(undistorted)
        # 桌面演示只显示一个注视点，多人时选画面中最大的人脸。
        self.primary_face = max(
            faces, key=lambda face: np.prod(face.bbox[1] - face.bbox[0]), default=None)
        for face in faces:
            self.gaze_estimator.estimate_gaze(undistorted, face)  # 估计视线方向，face.gaze_vector()是原始相机坐标系中的视线方向
            self._draw_face_bbox(face)  # true
            # self._draw_head_pose(face)
            self._draw_landmarks(face)  # true
            self._draw_face_template_model(face)  # false
            if self.show_gaze_vector:
                self._draw_gaze_vector(face)
            self._display_normalized_image(face)

        self.visualizer.image = self.visualizer.image[:, ::-1]
        return self.visualizer.image

    def _create_capture(self) -> cv2.VideoCapture:
        if self.config.demo.use_camera:
            cap = cv2.VideoCapture(0)
        elif self.config.demo.video_path:
            cap = cv2.VideoCapture(self.config.demo.video_path)
        else:
            raise ValueError
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.gaze_estimator.camera.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.gaze_estimator.camera.height)
        return cap

    def _create_output_dir(self) -> Optional[pathlib.Path]:
        if not self.config.demo.output_dir:
            return
        output_dir = pathlib.Path(self.config.demo.output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        return output_dir

    @staticmethod
    def _create_timestamp() -> str:
        dt = datetime.datetime.now()
        return dt.strftime('%Y%m%d_%H%M%S')

    def _create_video_writer(self) -> Optional[cv2.VideoWriter]:
        if not self.output_dir:
            return None
        ext = self.config.demo.output_file_extension
        if ext == 'mp4':
            fourcc = cv2.VideoWriter_fourcc(*'H264')
        elif ext == 'avi':
            fourcc = cv2.VideoWriter_fourcc(*'PIM1')
        else:
            raise ValueError
        output_path = self.output_dir / f'{self._create_timestamp()}.{ext}'
        writer = cv2.VideoWriter(output_path.as_posix(), fourcc, 30,   # 30是视频的帧率
                                 (self.gaze_estimator.camera.width,
                                  self.gaze_estimator.camera.height))
        if writer is None:
            raise RuntimeError
        return writer

    def _wait_key(self) -> None:
        key = cv2.waitKey(self.config.demo.wait_time) & 0xff
        if key in self.QUIT_KEYS:
            self.stop = True
        elif key == ord('b'):
            self.show_bbox = not self.show_bbox
        elif key == ord('l'):
            self.show_landmarks = not self.show_landmarks
        elif key == ord('h'):
            self.show_head_pose = not self.show_head_pose
        elif key == ord('n'):
            self.show_normalized_image = not self.show_normalized_image
        elif key == ord('t'):
            self.show_template_model = not self.show_template_model

    def _draw_face_bbox(self, face: Face) -> None:
        if not self.show_bbox:
            return
        self.visualizer.draw_bbox(face.bbox)

    def _draw_head_pose(self, face: Face) -> None:
        if not self.show_head_pose:
            return
        # Draw the axes of the model coordinate system
        length = self.config.demo.head_pose_axis_length
        self.visualizer.draw_model_axes(face, length, lw=2)

        euler_angles = face.head_pose_rot.as_euler('XYZ', degrees=True)
        pitch, yaw, roll = face.change_coordinate_system(euler_angles)
        logger.info(f'[head] pitch: {pitch:.2f}, yaw: {yaw:.2f}, '
                    f'roll: {roll:.2f}, distance: {face.distance:.2f}')

    def _draw_landmarks(self, face: Face) -> None:
        if not self.show_landmarks:
            return
        self.visualizer.draw_points(face.landmarks,
                                    color=(0, 255, 255),
                                    size=1)

    def _draw_face_template_model(self, face: Face) -> None:
        if not self.show_template_model:
            return
        self.visualizer.draw_3d_points(face.model3d,
                                       color=(255, 0, 525),
                                       size=1)

    def _display_normalized_image(self, face: Face) -> None:
        if not self.config.demo.display_on_screen:
            return
        if not self.show_normalized_image:
            return
        if self.config.mode == GazeEstimationMethod.MPIIGaze.name:
            reye = face.reye.normalized_image
            leye = face.leye.normalized_image
            normalized = np.hstack([reye, leye])
        elif self.config.mode == GazeEstimationMethod.MPIIFaceGaze.name:
            normalized = face.normalized_image
        else:
            raise ValueError
        if self.config.demo.use_camera:
            normalized = normalized[:, ::-1]
        cv2.imshow('normalized', normalized)

    def _draw_gaze_vector(self, face: Face) -> None:
        length = self.config.demo.gaze_visualization_length
        if self.config.mode == GazeEstimationMethod.MPIIGaze.name:
            for key in [FacePartsName.REYE, FacePartsName.LEYE]:
                eye = getattr(face, key.name.lower())
                self.visualizer.draw_3d_line(
                    eye.center, eye.center + length * eye.gaze_vector)
                pitch, yaw = np.rad2deg(eye.vector_to_angle(eye.gaze_vector))
                logger.info(
                    f'[{key.name.lower()}] pitch: {pitch:.2f}, yaw: {yaw:.2f}')
        elif self.config.mode == GazeEstimationMethod.MPIIFaceGaze.name:
            ##### 画线
            self.visualizer.draw_3d_line(
                face.center, face.center + length * face.gaze_vector)

            # ##### 用draw_facePOG函数画POG
            # origin = face.center  # 原始相机坐标系下的人脸中心
            # gaze_direction = face.gaze_vector  # (x, y, z)原始相机坐标系下的三维视线方向
            # rmat = face.head_pose_rot.as_matrix()
            # tvec = face.head_position
            # self.visualizer.draw_facePOG(gaze_direction, origin, rmat, tvec)
            ###### 画点
            # point0 = face.center
            # point1 = face.center + length * face.gaze_vector
            # points3d = np.vstack([point0, point1])
            # self.visualizer.draw_3d_points(points3d)
            # pitch, yaw = np.rad2deg(face.vector_to_angle(face.gaze_vector))
            # logger.info(f'[face] pitch: {pitch:.2f}, yaw: {yaw:.2f}')
            ##### 画POG
            # origin = face.center  # 原始相机坐标系下的人脸中心
            # gaze_direction = face.gaze_vector  # (x, y, z)原始相机坐标系下的三维视线方向
            #
            # self.visualizer.draw_facePOG(gaze_direction, origin)

            # # 修改图像的尺寸
            # # img = Image.open("R-C.png")
            # # out = img.resize((640, 480),Image.ANTIALIAS)
            # fout = 'R-C640x480.png'
            # # out.save(fout, 'png')
            # # 画在图像上
            # AD_img = cv2.imread(fout)
            # self.visualizer.draw_POG(gaze_direction, origin, AD_img)
            # AD_img = cv2.flip(AD_img, 1)
            # cv2.imshow('AD_img', AD_img)

            pitch, yaw = np.rad2deg(face.vector_to_angle(face.gaze_vector))
            logger.info(f'[face] pitch: {pitch:.2f}, yaw: {yaw:.2f}')
        else:
            raise ValueError


# def main():
#     config = load_config()
#     demo = Demo(config)
#     demo.run()
#
#
# if __name__ == '__main__':
#     main()
