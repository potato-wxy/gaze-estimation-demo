"""桌面演示的最新帧采集和全屏注视点显示。"""

from math import dist, isfinite
from threading import Lock

import cv2
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt


class LatestFrameCapture(QtCore.QThread):
    """持续读取相机，仅交付最新帧，避免在 Qt 消息队列里积压视频。"""

    def __init__(self, camera_id, parent=None):
        super().__init__(parent)
        self.camera_id = camera_id
        self._lock = Lock()
        self._frame = None

    def run(self):
        # 由同一线程负责打开、读取、释放设备，不在读取期间跨线程关闭。
        camera = cv2.VideoCapture(self.camera_id)
        try:
            while camera.isOpened() and not self.isInterruptionRequested():
                success, frame = camera.read()
                if not success:
                    break
                with self._lock:
                    self._frame = frame
        finally:
            camera.release()

    def take_latest(self):
        """清空已交付的帧，下一次轮询没有新帧时跳过推理。"""
        with self._lock:
            frame, self._frame = self._frame, None
        return frame


CAMERA_ABOVE_SCREEN_MM = 10.0
MM_PER_METER = 1000.0


def screen_gaze_position(face, screen_size_mm):
    """求视线与相机 Z=0 平面的交点，返回从屏幕左上角起算的相对位置。"""
    if face is None or face.gaze_vector is None:
        return None
    origin, direction = face.center, face.gaze_vector
    if origin[2] <= 0 or direction[2] >= 0:
        return None

    width_mm, height_mm = screen_size_mm.width(), screen_size_mm.height()
    if width_mm <= 0 or height_mm <= 0:
        return None
    distance = -origin[2] / direction[2]
    x_mm, y_mm = (origin[:2] + distance * direction[:2]) * MM_PER_METER
    # 摄像机 +X 指向用户左侧，+Y 向下。视频已镜像，十字按用户视角单独叠加。
    x = 0.5 - x_mm / width_mm
    y = (y_mm - CAMERA_ABOVE_SCREEN_MM) / height_mm
    # 保留屏幕外的交点，箭头仍需指向真实方向，不能裁剪到屏幕边缘。
    if isfinite(x) and isfinite(y):
        return float(x), float(y)
    return None


class GazeStabilizer:
    """平滑箭头与十字共用的目标坐标，不修改模型的三维视线。"""

    # 坐标以视频宽高归一化。大幅跳变需连续两帧落在相近位置才快速跟随。
    JUMP_DISTANCE = 0.12
    FIXATION_WEIGHT = 0.22
    SHIFT_WEIGHT = 0.85

    def __init__(self):
        self.reset()

    def reset(self):
        self._position = None
        self._pending = None

    def update(self, point):
        """注视时减小抖动，孤立的异常帧不拉动十字。"""
        if point is None:
            self.reset()
            return None
        if self._position is None:
            self._position = point
            return point

        weight = self.FIXATION_WEIGHT
        if dist(point, self._position) >= self.JUMP_DISTANCE:
            if self._pending is None or dist(point, self._pending) > self.JUMP_DISTANCE:
                self._pending = point
                return self._position
            weight = self.SHIFT_WEIGHT

        self._pending = None
        self._position = tuple(
            old + weight * (new - old) for old, new in zip(self._position, point))
        return self._position


class VideoView(QtWidgets.QWidget):
    """将完整视频作为虚拟屏幕，黑边不参与注视点坐标换算。"""

    CROSS_RADIUS = 14
    CROSS_WIDTH = 3
    OUTLINE_WIDTH = 5
    MAX_ARROW_LENGTH = 64
    ARROW_DISTANCE_RATIO = 0.4
    CROSS_GAP = 10
    MIN_ARROW_LENGTH = 8
    MAX_ARROW_HEAD = 12
    STATUS_DURATION_MS = 1200

    def __init__(self, camera, parent=None):
        super().__init__(parent)
        self._camera = camera
        self.show_arrow = True
        self.is_stabilized = True
        self._stabilizer = GazeStabilizer()
        self._status = QtWidgets.QLabel(self)
        self._status.setStyleSheet('color: white; background: #252525; padding: 6px 12px;')
        self._status.move(16, 16)
        self._status_timer = QtCore.QTimer(self)
        self._status_timer.setSingleShot(True)
        self._status_timer.timeout.connect(self._status.hide)
        self.clear()

    def clear(self):
        self._image = QtGui.QImage()
        self._origin = None
        self._outside_target = None
        self._raw_gaze = None
        self._gaze = None
        self._stabilizer.reset()
        self._status_timer.stop()
        self._status.hide()
        self.update()

    def toggle_arrow(self):
        """只切换箭头，保留当前十字与防抖状态。"""
        self.show_arrow = not self.show_arrow
        self.update()

    def toggle_stabilization(self):
        """切换时立即显示当前原始位置，不沿用上次开启时的落点。"""
        self.is_stabilized = not self.is_stabilized
        self._stabilizer.reset()
        self._gaze = self._raw_gaze
        self._status.setText('十字防抖已开启' if self.is_stabilized else '十字防抖已关闭')
        self._status.adjustSize()
        self._status.show()
        self._status_timer.start(self.STATUS_DURATION_MS)
        self.update()

    def set_frame(self, mirrored_frame, face):
        """视频和十字取自同一次推理，丢失人脸时不保留上次落点。"""
        rgb = cv2.cvtColor(mirrored_frame, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        self._image = QtGui.QImage(
            rgb.data, width, height, rgb.strides[0], QtGui.QImage.Format_RGB888).copy()
        self._update_gaze(face)
        self.update()

    def _update_gaze(self, face):
        """起点来自镜像前的相机画面，目标已经是用户视角，只翻转起点。"""
        screen = self.window().windowHandle().screen()
        target = screen_gaze_position(face, screen.physicalSize())
        self._origin = None
        self._outside_target = None
        if target is not None:
            x, y = self._camera.project_points(face.center[None, :])[0]
            self._origin = (1 - x / (self._image.width() - 1), y / (self._image.height() - 1))
            if not all(0 <= value <= 1 for value in target):
                self._outside_target = target
                target = None
        self._raw_gaze = target
        self._gaze = (self._stabilizer.update(self._raw_gaze)
                      if self.is_stabilized else self._raw_gaze)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), Qt.black)
        if self._image.isNull():
            return
        size = self._image.size().scaled(self.size(), Qt.KeepAspectRatio)
        video_rect = QtCore.QRect(QtCore.QPoint(), size)
        video_rect.moveCenter(self.rect().center())
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        painter.drawImage(video_rect, self._image)
        if self._origin is None:
            return
        painter.setClipRect(video_rect)
        target = self._video_point(self._gaze or self._outside_target, video_rect)
        if self.show_arrow:
            self._draw_arrow(painter, self._video_point(self._origin, video_rect), target)
        if self._gaze is not None:
            self._draw_cross(painter, target)

    @staticmethod
    def _video_point(position, video_rect):
        """先映射到等比缩放后的实际视频区域，再计算箭头方向。"""
        x = video_rect.left() + round(position[0] * (video_rect.width() - 1))
        y = video_rect.top() + round(position[1] * (video_rect.height() - 1))
        return QtCore.QPointF(x, y)

    def _draw_arrow(self, painter, origin, target):
        """沿起点到目标的连线截取短箭头，靠近十字时缩短，重合时隐藏。"""
        line = QtCore.QLineF(origin, target)
        distance = line.length()
        length = min(self.MAX_ARROW_LENGTH, distance * self.ARROW_DISTANCE_RATIO,
                     distance - self.CROSS_RADIUS - self.CROSS_GAP)
        if length < self.MIN_ARROW_LENGTH:
            return

        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.translate(origin)
        painter.rotate(-line.angle())
        head = min(self.MAX_ARROW_HEAD, length * 0.45)
        shaft = min(2.0, head / 4)
        neck = length - head
        shape = QtGui.QPolygonF([
            QtCore.QPointF(0, -shaft), QtCore.QPointF(neck, -shaft),
            QtCore.QPointF(neck, -head / 2), QtCore.QPointF(length, 0),
            QtCore.QPointF(neck, head / 2), QtCore.QPointF(neck, shaft),
            QtCore.QPointF(0, shaft)])
        painter.setPen(QtGui.QPen(Qt.black, 1))
        painter.setBrush(Qt.cyan)
        painter.drawPolygon(shape)
        painter.restore()

    def _draw_cross(self, painter, target):
        """在视频缩放后绘制，十字大小不随摄像头分辨率变化。"""
        x, y = int(target.x()), int(target.y())
        radius = self.CROSS_RADIUS
        for color, width in ((Qt.black, self.OUTLINE_WIDTH), (Qt.red, self.CROSS_WIDTH)):
            painter.setPen(QtGui.QPen(color, width))
            painter.drawLine(x - radius, y, x + radius, y)
            painter.drawLine(x, y - radius, x, y + radius)
