from typing import Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .camera import Camera
from .face import Face
from .face_model import MODEL3D
from .KalmanFilter1D import Kalman1D

import winreg
import wmi

AXIS_COLORS = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]


def PlaneEquation(rmat, tmat):
    """
      Usage:
        Given rotation matrix, this function compute the equation of x-y plane.
      Algorithm:
        The normal vector of the plane is z-axis in rotation matrix. And tmat provide on point in the plane. It is easy to infer the equation.
      Input:
        matrix: numpy array, the shape is (3,3)
      Return: (a, b, c, d), where the equation of plane is ax + by + cz = d
    """

    assert type(rmat) == type(np.zeros(0)) and rmat.shape == (3, 3), "There is an error about rmat."
    assert type(tmat) == type(np.zeros(0)) and tmat.size == 3, "There is an error about tmat."

    n = rmat[2,:]
    origin = np.reshape(tmat, (3))

    a = n[0]
    b = n[1]
    c = n[2]

    d = origin[0] * n[0] + \
        origin[1] * n[1] + \
        origin[2] * n[2]
    return np.array([a, b, c, d])


def Gaze3DTo2D(gaze, origin, rmat, tmat, require3d=False):
    """
      Usage:
        Convert 3D gaze direction to 2D gaze point in screen.
      Algorithm:
        We fisrt compute the equation of screen plane and then compute the intersection of the plane and gaze.
      Input:
        gaze: numpy array, the shape is (3,).
        origin: numpy array, the shape is (3,). It is the origin of gaze direction.
        rmat: numpy array, the shape is (3, 3). Convert SCS to CCS.
        tmat: numpy array, the shape is (3,).
    """
    assert type(gaze) == type(np.zeros(0)) and gaze.shape == (3,), "There is an error about gaze."
    assert type(origin) == type(np.zeros(0)) and origin.shape == (3,), "There is an error about origin."
    assert type(rmat) == type(np.zeros(0)) and rmat.shape == (3, 3), "There is an error about rmat."
    assert type(tmat) == type(np.zeros(0)) and tmat.size == 3, "There is an error about tmat."

    tmat = np.reshape(tmat, (3, 1))

    plane = PlaneEquation(rmat, tmat)
    plane_w = plane[0:3]
    plane_b = plane[3]

    a11 = gaze[1]
    a12 = -gaze[0]
    a13 = 0
    b1 = gaze[1] * origin[0] - gaze[0] * origin[1]

    a21 = 0
    a22 = gaze[2]
    a23 = -gaze[1]
    b2 = gaze[2] * origin[1] - gaze[1] * origin[2]

    line_w = np.array([[a11, a12, a13], [a21, a22, a23]])
    line_b = np.array([[b1], [b2]])

    matrix = np.insert(line_w, 2, plane_w, axis=0)
    bias = np.insert(line_b, 2, plane_b, axis=0)

    point = np.linalg.solve(matrix, bias)
    point = np.reshape(point, (3, 1))

    if not require3d:
        result = np.dot(np.linalg.inv(rmat), point - tmat)
        return np.array([result[0], result[1]])
    else:
        return point

# Functions to calculate relative rotation matrices for gaze dir. and head pose
def R_x(theta):
    sin_ = np.sin(theta)
    cos_ = np.cos(theta)
    return np.array([
        [1., 0., 0.],
        [0., cos_, -sin_],
        [0., sin_, cos_]
    ]).astype(np.float32)

def R_y(phi):
    sin_ = np.sin(phi)
    cos_ = np.cos(phi)
    return np.array([
        [cos_, 0., sin_],
        [0., 1., 0.],
        [-sin_, 0., cos_]
    ]).astype(np.float32)

def calculate_rotation_matrix(e):
    return np.matmul(R_y(e[1]), R_x(e[0]))

def pitchyaw_to_vector(pitchyaw):
    vector = np.zeros((3, 1))
    vector[0, 0] = np.cos(pitchyaw[0]) * np.sin(pitchyaw[1])
    vector[1, 0] = np.sin(pitchyaw[0])
    vector[2, 0] = np.cos(pitchyaw[0]) * np.cos(pitchyaw[1])
    return vector

def camera_to_monitor(x_cam_mm, y_cam_mm, w_pixels, h_pixels, w_mm, h_mm):
    # assumes in-build laptop camera, located centered and 10 mm above display
    # update this function for you camera and monitor using: https://github.com/computer-vision/takahashi2012cvpr
    x_mon_pixel = np.ceil(int(w_pixels/2) - x_cam_mm * w_pixels / w_mm)
    y_mon_pixel = np.ceil((y_cam_mm - 10.0) * h_pixels / h_mm)

    return x_mon_pixel, y_mon_pixel

class Visualizer:
    def __init__(self, camera: Camera):
        self._camera = camera

        self.image: Optional[np.ndarray] = None

    def set_image(self, image: np.ndarray) -> None:
        self.image = image

    def draw_bbox(self,
                  bbox: np.ndarray,
                  color: Tuple[int, int, int] = (204, 255, 204),
                  lw: int = 1) -> None:
        assert self.image is not None
        assert bbox.shape == (2, 2)
        bbox = np.round(bbox).astype(int).tolist()
        cv2.rectangle(self.image, tuple(bbox[0]), tuple(bbox[1]), color, lw)

    @staticmethod
    def _convert_pt(point: np.ndarray) -> Tuple[int, int]:
        return tuple(np.round(point).astype(int).tolist())

    def draw_points(self,
                    points: np.ndarray,
                    color: Tuple[int, int, int] = (0, 0, 255),
                    size: int = 3) -> None:
        assert self.image is not None
        assert points.shape[1] == 2
        for pt in points:
            pt = self._convert_pt(pt)
            cv2.circle(self.image, pt, size, color, cv2.FILLED)

    def draw_faceCross(self, point, color, crosssize=20, thickness=2):
        Prow0 = self._convert_pt(point[0] - np.array([crosssize / 2, 0]))  # tuple:1 (list:2)# 起点
        Prow1 = self._convert_pt(point[0] + np.array([crosssize / 2, 0]))  # 终点
        cv2.line(self.image, Prow0, Prow1, color, thickness, cv2.LINE_AA)
        Pline0 = self._convert_pt(point[0] - np.array([0, crosssize / 2]))  # 起点
        Pline1 = self._convert_pt(point[0] + np.array([0, crosssize / 2]))  # 终点
        cv2.line(self.image, Pline0, Pline1, color, thickness, cv2.LINE_AA)


    def draw_facePOG(self, gaze_direction, origin, rmat, rvec, tvec,
                 color: Tuple[int, int, int] = (255, 0, 255),
                 size=3):
        rmat = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        tvec = np.array([170, 0, 0])

        gaze_point = Gaze3DTo2D(gaze_direction, origin, rmat, tvec, require3d=True)  # tuple:(3,1) 0.00319,0.09906, 0.30113
        gaze_point = gaze_point.reshape(-1, 3)
        points2d = self._camera.project_points(gaze_point)  # ndarray(1,2)

        # self.draw_faceCross(points2d, color=color, crosssize=20, thickness=size)

        # 获取显示器的参数
        width, height = 0, 0
        widthResolution, heightResolution = 0, 0
        PATH = "SYSTEM\\ControlSet001\\Enum\\"
        m = wmi.WMI()
        # 获取屏幕信息
        monitors = m.Win32_DesktopMonitor()
        for m in monitors:
            subPath = m.PNPDeviceID  #
            # 可能有多个注册表
            if subPath == None:
                continue
            infoPath = PATH + subPath + "\\Device Parameters"
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, infoPath)
            # 屏幕信息按照一定的规则保存（EDID）
            value = winreg.QueryValueEx(key, "EDID")[0]
            winreg.CloseKey(key)

            # 屏幕实际尺寸
            width, height = value[21], value[22]  # 单位为cm  34, 19
            # 推荐屏幕分辨率
            widthResolution = value[56] + (value[58] >> 4) * 256
            heightResolution = value[59] + (value[61] >> 4) * 256

        w_mm = width * 10
        h_mm = height * 10
        h_pixels = heightResolution
        w_pixels = widthResolution
        w_ratio = w_mm / w_pixels
        h_ratio = h_mm / h_pixels

        points2d[:,0] = points2d[:,0] / w_ratio
        points2d[:,1] = points2d[:,1] / h_ratio

        display = np.ones((h_pixels, w_pixels, 3), np.float32)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(display, '.', (int(points2d[:,0]), int(points2d[:,1])), font, 0.5, (0, 0, 255), 10, cv2.LINE_AA)
        cv2.namedWindow("por", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("por", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.imshow('por', display)

    def draw_POG(self, gaze_direction, origin,
                 color: Tuple[int, int, int] = (255, 0, 255),
                 size=2):

        rmat = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        tvec = np.array([1, 0, 0])

        gaze_point = Gaze3DTo2D(gaze_direction, origin, rmat, tvec, require3d=True)
        gaze_point = gaze_point.reshape(-1, 3)

        points2d = self._camera.project_points(gaze_point)  # ndarray:(1,2)

        crosssize = 40

        Prow0 = self._convert_pt(points2d[0] - np.array([crosssize/2, 0]))  # tuple:1 (list:2)# 起点
        Prow1 = self._convert_pt(points2d[0] + np.array([crosssize/2, 0]))  # 终点
        cv2.line(self.image, Prow0, Prow1, color, size, cv2.LINE_AA)
        Pline0 = self._convert_pt(points2d[0] - np.array([0, crosssize/2]))  # 起点
        Pline1 = self._convert_pt(points2d[0] + np.array([0, crosssize/2]))  # 终点
        cv2.line(self.image, Pline0, Pline1, color, size, cv2.LINE_AA)





    #####few shot的代码
    # def draw_PoG(self, h_n, g_n, inverse_M, gaze_cam_origin, patch):
    #     # h_n：归一化相机坐标系下的头部姿势：eye_or_face.normalized_head_rot2d
    #     # g_n：模型预测的归一化相机坐标系下的视线方向，pitch_yaw
    #
    #     # initialize Kalman filter for the on-screen gaze point-of regard
    #     kalman_filter_gaze = list()
    #     kalman_filter_gaze.append(Kalman1D(sz=100, R=0.01 ** 2))
    #
    #     if type(g_n) is np.ndarray:
    #
    #         # verify that g_n can be transformed back
    #         # to the screen's pixel location shown
    #         # during calibration
    #         gaze_n_vector = pitchyaw_to_vector(g_n)
    #         gaze_n_vector = gaze_n_vector.reshape(3, 1)
    #         gaze_n_vector /= np.linalg.norm(gaze_n_vector)
    #
    #         gaze_n_forward = -gaze_n_vector
    #         g_cam_forward = inverse_M * gaze_n_forward
    #         g_cam_forward = g_cam_forward / np.linalg.norm(g_cam_forward)
    #
    #         # compute the POR on z=0 plane
    #         d = -gaze_cam_origin[2] / g_cam_forward[2]
    #         por_cam_x = gaze_cam_origin[0] + d * g_cam_forward[0]   # ndarray:(3,)
    #         por_cam_y = gaze_cam_origin[1] + d * g_cam_forward[1]   # ndarray:(3,)
    #         por_cam_z = 0.0
    #
    #         # 获取显示器的参数
    #         width, height = 0, 0
    #         widthResolution, heightResolution = 0, 0
    #         PATH = "SYSTEM\\ControlSet001\\Enum\\"
    #         m = wmi.WMI()
    #         # 获取屏幕信息
    #         monitors = m.Win32_DesktopMonitor()
    #         for m in monitors:
    #             subPath = m.PNPDeviceID  #
    #             # 可能有多个注册表
    #             if subPath == None:
    #                 continue
    #             # 这个路径这里就是你的显示器在注册表中的路径，比如我现在的电脑是在HKEY_LOCAL_MACHINE下面的路径：
    #             # \SYSTEM\ControlSet001\Enum\DISPLAY\CMN1604\1&8713bca&0&UID0\Device Parameters
    #             infoPath = PATH + subPath + "\\Device Parameters"
    #             key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, infoPath)
    #             # 屏幕信息按照一定的规则保存（EDID）
    #             value = winreg.QueryValueEx(key, "EDID")[0]
    #             winreg.CloseKey(key)
    #
    #             # 屏幕实际尺寸
    #             width, height = value[21], value[22]  # 单位为cm
    #             # 推荐屏幕分辨率
    #             widthResolution = value[56] + (value[58] >> 4) * 256
    #             heightResolution = value[59] + (value[61] >> 4) * 256
    #
    #         w_mm = width*10
    #         h_mm = height*10
    #         h_pixels = heightResolution
    #         w_pixels = widthResolution
    #         x_pixel_hat, y_pixel_hat = camera_to_monitor(por_cam_x, por_cam_y, w_pixels, h_pixels, w_mm, h_mm)  # ndarray(3)
    #
    #         # output_tracked = kalman_filter_gaze[0].update(x_pixel_hat + 1j * y_pixel_hat)
    #         # x_pixel_hat, y_pixel_hat = np.ceil(x_pixel_hat), np.ceil(y_pixel_hat)
    #
    #         # show point of regard on screen
    #         display = np.ones((h_pixels, w_pixels, 3), np.float32)
    #         h, w, c = patch.shape
    #         display[0:h, int(w_pixels / 2 - w / 2):int(w_pixels / 2 + w / 2), :] = 1.0 * patch / 255.0
    #         font = cv2.FONT_HERSHEY_SIMPLEX
    #         cv2.putText(display, '.', (int(x_pixel_hat), int(y_pixel_hat)), font, 0.5, (0, 0, 255), 10, cv2.LINE_AA)
    #         cv2.namedWindow("por", cv2.WINDOW_NORMAL)
    #         cv2.setWindowProperty("por", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    #         cv2.imshow('por', display)


    def draw_3d_points(self,
                       points3d: np.ndarray,
                       color: Tuple[int, int, int] = (255, 204, 255),
                       size=3) -> None:
        assert self.image is not None
        assert points3d.shape[1] == 3
        points2d = self._camera.project_points(points3d)   # 得到的是像素坐标
        self.draw_points(points2d, color=color, size=size)



    def draw_3d_line(self,
                     point0: np.ndarray,
                     point1: np.ndarray,
                     color: Tuple[int, int, int] = (255, 255, 0),
                     lw=2) -> None:
        assert self.image is not None
        assert point0.shape == point1.shape == (3, )
        points3d = np.vstack([point0, point1])
        points2d = self._camera.project_points(points3d)  # ndarray:(2, 2)
        a = points2d[0]  # ndarray(2)
        pt0 = self._convert_pt(points2d[0])    # 起点 tuple:2(int)
        pt1 = self._convert_pt(points2d[1])   # 终点
        cv2.line(self.image, pt0, pt1, color, lw, cv2.LINE_AA)

    def draw_model_axes(self, face: Face, length: float, lw: int = 2) -> None:
        assert self.image is not None
        assert face is not None
        assert face.head_pose_rot is not None
        assert face.head_position is not None
        assert face.landmarks is not None
        # Get the axes of the model coordinate system
        axes3d = np.eye(3, dtype=float) @ Rotation.from_euler(
            'XYZ', [0, np.pi, 0]).as_matrix()
        axes3d = axes3d * length
        axes2d = self._camera.project_points(axes3d,
                                             face.head_pose_rot.as_rotvec(),
                                             face.head_position)
        center = face.landmarks[MODEL3D.NOSE_INDEX]
        center = self._convert_pt(center)
        for pt, color in zip(axes2d, AXIS_COLORS):
            pt = self._convert_pt(pt)
            cv2.line(self.image, center, pt, color, lw, cv2.LINE_AA)
