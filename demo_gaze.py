from PyQt5 import QtCore, QtWidgets
import sys
import cv2
import numpy as np
import glob
from demo import Demo
from desktop_video import LatestFrameCapture, VideoView
from gaze_estimation.utils import load_config
from PyQt5.QtGui import QPixmap
from PyQt5.QtCore import Qt


class Ui_MainWindow(QtWidgets.QWidget):
    FRAME_POLL_INTERVAL_MS = 30
    CAMERA_ID = 0

    def __init__(self, parent=None):
        super().__init__(parent)  # 父类的构造函数

        self.timer_camera = QtCore.QTimer(self)
        self.capture = None
        self._home_geometry = None

        self.config = load_config()
        self.demo = Demo(self.config)
        self.demo.show_bbox = False
        self.demo.show_landmarks = False
        # 全屏箭头与十字在同一显示坐标系绘制，避免叠加原来的三维投影线。
        self.demo.show_gaze_vector = False
        # 保留原始标定值，避免后续帧使用已经缩放或去畸变的参数。
        camera = self.demo.gaze_estimator.camera
        self.mtx = camera.camera_matrix.copy()
        self.dist = camera.dist_coefficients.copy()
        self.calibration_size = (camera.width, camera.height)

        self.set_ui()     # 初始化程序界面
        self.slot_init()  # 初始化槽函数

    '''程序界面布局'''

    def set_ui(self):
        self.__layout_main = QtWidgets.QHBoxLayout()  # 总布局
        self.__layout_fun_button = QtWidgets.QVBoxLayout()  # 按键布局
        self.__layout_data_show = QtWidgets.QVBoxLayout()  # 数据(视频)显示布局
        self.button_clib_camera = QtWidgets.QPushButton('相机标定')
        self.button_open_camera = QtWidgets.QPushButton('打开相机')  # 建立用于打开摄像头的按键
        self.button_close = QtWidgets.QPushButton('退出')  # 建立用于退出程序的按键
        self.button_clib_camera.setMinimumHeight(50)   # 设置按键大小
        self.button_open_camera.setMinimumHeight(50)
        self.button_close.setMinimumHeight(50)

        # self.button_close.move(10, 100)  # 移动按键
        '''信息显示'''
        self.label_show_camera = QtWidgets.QLabel()  # 定义显示视频的Label
        self.label_show_camera.setFixedSize(641, 481)  # 给显示视频的Label设置大小为641x481
        pixmap = QPixmap("img.png")
        # 获取 QLabel 的宽度和高度，并使用 scaled() 方法自适应大小
        scaled_pixmap = pixmap.scaled(self.label_show_camera.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.label_show_camera.setPixmap(scaled_pixmap)
        '''把按键加入到按键布局中'''
        self.__layout_fun_button.addWidget(self.button_clib_camera)  # 把相机校准的按键放到按键布局中
        self.__layout_fun_button.addWidget(self.button_open_camera)  # 把打开摄像头的按键放到按键布局中
        self.__layout_fun_button.addWidget(self.button_close)  # 把退出程序的按键放到按键布局中
        '''把某些控件加入到总布局中'''
        self.__layout_main.addLayout(self.__layout_fun_button)  # 把按键布局加入到总布局中
        self.__layout_main.addWidget(self.label_show_camera)  # 把用于显示视频的Label加入到总布局中
        '''总布局布置好后就可以把总布局作为参数传入下面函数'''
        self.home = QtWidgets.QWidget()
        self.home.setLayout(self.__layout_main)
        self.video_view = VideoView(self.demo.gaze_estimator.camera)
        self.pages = QtWidgets.QStackedLayout(self)
        self.pages.addWidget(self.home)
        self.pages.addWidget(self.video_view)
        self.button_open_camera.setToolTip('全屏后按 G 切换短箭头，S 切换十字防抖，Esc 关闭相机并返回')

    '''初始化所有槽函数'''

    def slot_init(self):
        self.button_clib_camera.clicked.connect(
            self.button_camera_correct_clicked)  # 若该按键被点击，则调用button_camera_correct_clicked()
        self.button_open_camera.clicked.connect(
            self.button_open_camera_clicked)  # 若该按键被点击，则调用button_open_camera_clicked()
        self.timer_camera.timeout.connect(self.show_camera)  # 若定时器结束，则调用show_camera()
        # self.button_close.clicked.connect(self.close)  # 若该按键被点击，则调用close()，注意这个close是父类QtWidgets.QWidget自带的，会关闭程序
        self.button_close.clicked.connect(self.close)
    '''槽函数之一'''

    def button_camera_correct_clicked(self):
        msg = QtWidgets.QMessageBox.warning(self, 'warning', "即将开始相机标定，确保已经准备好棋盘格", buttons=QtWidgets.QMessageBox.Ok)
        # camera = cv2.VideoCapture(0)
        # i = 1
        # while i < 50:
        #     _, frame = camera.read()
        #     cv2.imwrite("./images/" + str(i) + '.png', frame,
        #                 [int(cv2.IMWRITE_PNG_COMPRESSION), 0])
        #     # cv2.imshow('frame', frame)
        #
        #     show = cv2.resize(frame, (640, 480))  # 把读到的帧的大小重新设置为 640x480
        #     show = cv2.cvtColor(show, cv2.COLOR_BGR2RGB)  # 视频色彩转换回RGB，这样才是现实的颜色
        #     showImage = QtGui.QImage(show.data, show.shape[1], show.shape[0],
        #                              QtGui.QImage.Format_RGB888)  # 把读取到的视频数据变成QImage形式
        #     self.label_show_camera.setPixmap(QtGui.QPixmap.fromImage(showImage))  # 往显示视频的Label里 显示QImage
        #     i += 1
        #     if cv2.waitKey(200) & 0xFF == 27:  # 按ESC键退出
        #         break
        # # 50张棋盘格图像采集完成，接下来计算相机内外参
        # camera.release()

        # frame = cv2.imread(".//images//17.png")
        # show = cv2.resize(frame, (640, 480))  # 把读到的帧的大小重新设置为 640x480
        # show = cv2.cvtColor(show, cv2.COLOR_BGR2RGB)  # 视频色彩转换回RGB，这样才是现实的颜色
        # showImage = QtGui.QImage(show.data, show.shape[1], show.shape[0],
        #                          QtGui.QImage.Format_RGB888)  # 把读取到的视频数据变成QImage形式
        # self.label_show_camera.setPixmap(QtGui.QPixmap.fromImage(showImage))  # 往显示视频的Label里 显示QImage

        objp = np.zeros((6 * 9, 3), np.float32)
        objp[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2)  # 将世界坐标系建在标定板上，所有点的Z坐标全部为0，所以只需要赋值x和y
        objp = 2.6 * objp  # 打印棋盘格一格的边长为2.6cm
        images = glob.glob("./images/*.png")  # 黑白棋盘的图片路径
        obj_points = []
        img_points = []
        calibration_size = None
        for i in images:
            img = cv2.imread(i)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            ret, corners = cv2.findChessboardCorners(gray, (9, 6), None)
            if not ret:
                continue
            # images 还包含不同尺寸的推理截图，只有棋盘图能决定标定分辨率。
            if calibration_size is not None and calibration_size != gray.shape[::-1]:
                QtWidgets.QMessageBox.warning(self, '相机标定', '棋盘图分辨率不一致，已保留原参数。')
                return
            calibration_size = gray.shape[::-1]
            obj_points.append(objp)
            img_points.append(cv2.cornerSubPix(
                gray, corners, (5, 5), (-1, -1),
                (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 30, 0.001)))
        if not img_points:
            QtWidgets.QMessageBox.warning(self, '相机标定', '未检测到完整棋盘，已保留原参数。')
            return
        _, self.mtx, self.dist, _, _ = cv2.calibrateCamera(
            obj_points, img_points, calibration_size, None, None)
        self.calibration_size = calibration_size
        msg = QtWidgets.QMessageBox.warning(self, 'warning', "相机标定完成，可以开始视线估计", buttons=QtWidgets.QMessageBox.Ok)



    def button_open_camera_clicked(self):
        """收到首帧后再进入全屏，打开失败时留在原界面。"""
        if self.capture is not None:
            return
        self.button_open_camera.setEnabled(False)
        self.button_clib_camera.setEnabled(False)
        self.button_open_camera.setText('打开中…')
        self.capture = LatestFrameCapture(self.CAMERA_ID, self)
        self.capture.start()
        self.timer_camera.start(self.FRAME_POLL_INTERVAL_MS)

    def show_camera(self):
        """只在有新帧时推理，画面与注视点一起提交给界面。"""
        if self.capture is None:
            return
        if not self.capture.isRunning():
            self.stop_camera()
            QtWidgets.QMessageBox.warning(self, '相机', '无法读取相机画面，请检查设备连接。')
            return
        frame = self.capture.take_latest()
        if frame is None:
            return
        if self._home_geometry is None:
            self._home_geometry = self.saveGeometry()
            self.pages.setCurrentWidget(self.video_view)
            self.showFullScreen()

        image = self.demo.run(frame, self.mtx, self.dist, self.calibration_size)
        self.video_view.set_frame(image, self.demo.primary_face)

    def stop_camera(self):
        """结束采集并恢复启动相机之前的窗口位置和大小。"""
        if self.capture is None:
            return
        self.timer_camera.stop()
        self.capture.requestInterruption()
        self.capture.wait()
        self.capture.deleteLater()
        self.capture = None
        self.video_view.clear()
        if self._home_geometry is not None:
            self.pages.setCurrentWidget(self.home)
            self.showNormal()
            self.restoreGeometry(self._home_geometry)
            self._home_geometry = None
        self.button_open_camera.setText('打开相机')
        self.button_open_camera.setEnabled(True)
        self.button_clib_camera.setEnabled(True)

    def keyPressEvent(self, event):
        if self.capture is not None and event.key() == Qt.Key_Escape:
            self.stop_camera()
            return
        if self.capture is not None and event.key() == Qt.Key_G:
            if not event.isAutoRepeat():
                self.video_view.toggle_arrow()
            return
        if self.capture is not None and event.key() == Qt.Key_S:
            if not event.isAutoRepeat():
                self.video_view.toggle_stabilization()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event):
        self.stop_camera()
        super().closeEvent(event)


if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)  # 固定的，表示程序应用
    ui = Ui_MainWindow()  # 实例化Ui_MainWindow
    ui.setWindowTitle("视线估计平台")
    ui.show()  # 调用ui的show()以显示。同样show()是源于父类QtWidgets.QWidget的
    sys.exit(app.exec_())  # 不加这句，程序界面会一闪而过
