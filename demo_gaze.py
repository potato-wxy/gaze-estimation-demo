from PyQt5 import QtCore, QtGui, QtWidgets
import sys
import cv2
import numpy as np
import glob
from demo import Demo
from gaze_estimation.utils import load_config
from PIL import Image
from PyQt5.QtGui import QPixmap, QImage, QPainter
from PyQt5.QtWidgets import QApplication, QLabel
from PyQt5.QtCore import Qt

class Ui_MainWindow(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)  # 父类的构造函数

        self.timer_camera = QtCore.QTimer()  # 定义定时器，用于控制显示视频的帧率
        self.cap = cv2.VideoCapture()  # 视频流
        self.CAM_NUM = 0  # 为0时表示视频流来自笔记本内置摄像头

        self.mtx = [[595.63634982, 0., 353.69473266],    # 相机内参矩阵 u0=320,v0=240,fx=640,fy=640
                     [0., 595.27746246, 224.01134454],
                     [0.,   0.,   1.]]  #默认相机内参矩阵
        self.dist = [1.16623349e-01, -1.01197424e+00, -3.02093914e-03,
                     -9.15056844e-04,  1.81875875e+00]  #默认相机畸变向量
        #
        self.config = load_config()
        self.demo = Demo(self.config)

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
        self.setLayout(self.__layout_main)  # 到这步才会显示所有控件

    '''初始化所有槽函数'''

    def slot_init(self):
        self.button_clib_camera.clicked.connect(
            self.button_camera_correct_clicked)  # 若该按键被点击，则调用button_camera_correct_clicked()
        self.button_open_camera.clicked.connect(
            self.button_open_camera_clicked)  # 若该按键被点击，则调用button_open_camera_clicked()
        self.timer_camera.timeout.connect(self.show_camera)  # 若定时器结束，则调用show_camera()
        # self.button_close.clicked.connect(self.close)  # 若该按键被点击，则调用close()，注意这个close是父类QtWidgets.QWidget自带的，会关闭程序
        self.button_close.clicked.connect(QtWidgets.qApp.quit)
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
        for i in images:
            img = cv2.imread(i)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            size = gray.shape[::-1]
            ret, corners = cv2.findChessboardCorners(gray, (9, 6), None)
            if ret:
                obj_points.append(objp)
                corners2 = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                                            (cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 30, 0.001))
                if [corners2]:
                    img_points.append(corners2)
                else:
                    img_points.append(corners)
                cv2.drawChessboardCorners(img, (9, 6), corners, ret)  # 记住，OpenCV的绘制函数一般无返回值
                cv2.waitKey(1)
        _, mtx, dist, _, _ = cv2.calibrateCamera(obj_points, img_points, size, None, None)
        self.mtx = mtx
        self.dist = dist
        msg = QtWidgets.QMessageBox.warning(self, 'warning', "相机标定完成，可以开始视线估计", buttons=QtWidgets.QMessageBox.Ok)



    def button_open_camera_clicked(self):
        if self.timer_camera.isActive() == False:  # 若定时器未启动
            flag = self.cap.open(self.CAM_NUM)  # 参数是0，表示打开笔记本的内置摄像头，参数是视频文件路径则打开视频
            if flag == False:  # flag表示open()成不成功
                msg = QtWidgets.QMessageBox.warning(self, 'warning', "请检查相机于电脑是否连接正确", buttons=QtWidgets.QMessageBox.Ok)
            else:
                self.timer_camera.start(30)  # 定时器开始计时30ms，结果是每过30ms从摄像头中取一帧显示
                self.button_open_camera.setText('关闭相机')
        else:
            self.timer_camera.stop()  # 关闭定时器
            self.cap.release()  # 释放视频流
            self.label_show_camera.clear()  # 清空视频显示区域
            self.button_open_camera.setText('打开相机')

    def show_camera(self):
        flag, self.image = self.cap.read()  # 从视频流中读取
        if not flag:
            return

        # self.config = load_config()
        # self.demo = Demo(self.config)
        cv2.imwrite("./images/" + 'capread.png', self.image, [int(cv2.IMWRITE_PNG_COMPRESSION), 0])
        face_image = self.demo.run(self.image, self.mtx, self.dist) # 图像，相机内参矩阵，相机畸变参数(默认）
        # face_image = self.image
        show = cv2.resize(face_image, (640, 480))  # 把读到的帧的大小重新设置为 640x480
        show = cv2.cvtColor(show, cv2.COLOR_BGR2RGB)  # 视频色彩转换回RGB，这样才是现实的颜色
        showImage = QtGui.QImage(show.data, show.shape[1], show.shape[0],
                                 QtGui.QImage.Format_RGB888)  # 把读取到的视频数据变成QImage形式
        self.label_show_camera.setPixmap(QtGui.QPixmap.fromImage(showImage))  # 往显示视频的Label里 显示QImage


if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)  # 固定的，表示程序应用
    ui = Ui_MainWindow()  # 实例化Ui_MainWindow
    ui.setWindowTitle("视线估计平台")
    ui.show()  # 调用ui的show()以显示。同样show()是源于父类QtWidgets.QWidget的
    sys.exit(app.exec_())  # 不加这句，程序界面会一闪而过