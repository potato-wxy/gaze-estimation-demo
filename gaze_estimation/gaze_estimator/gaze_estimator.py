import logging
from typing import List

import cv2
import numpy as np
import torch
from torchvision.utils import save_image
import yacs.config

from ..models import create_model
from ..transforms import create_transform
from ..types import GazeEstimationMethod
from .common import MODEL3D, Camera, Face, FacePartsName
from .head_pose_estimation import HeadPoseNormalizer, LandmarkEstimator

logger = logging.getLogger(__name__)


class GazeEstimator:
    EYE_KEYS = [FacePartsName.REYE, FacePartsName.LEYE]

    def __init__(self, config: yacs.config.CfgNode):
        self._config = config

        self.camera = Camera(config.gaze_estimator.camera_params)  # 默认是空
        self._normalized_camera = Camera(
            config.gaze_estimator.normalized_camera_params)  # 'data/calib/normalized_camera_params_eye.yaml'

        self._landmark_estimator = LandmarkEstimator(config)  # 脸部关键点
        self._head_pose_normalizer = HeadPoseNormalizer(  # 头部姿态归一化，利用相机的一些标准化参数
            self.camera, self._normalized_camera,
            self._config.gaze_estimator.normalized_camera_distance)
        self._gaze_estimation_model = self._load_model()  # 视线估计模型
        self._transform = create_transform(config)  # 用于将图像变成时候模型处理的格式

    def _load_model(self) -> torch.nn.Module:
        model = create_model(self._config)
        checkpoint = torch.load(self._config.gaze_estimator.checkpoint,  # 默认这个checkpoint是空？
                                map_location='cuda')
        # # 将模型中的module删掉
        # model_dict = model.state_dict()
        # pretrained_dict = checkpoint['state_dict']
        # from collections import OrderedDict
        # new_state_dict = OrderedDict()
        # for k, v in pretrained_dict.items():
        #      # if "fc" in k:  # the author model need to remove fc 1000 param，移除全连接，模型分类输出是10，如果模型不是最后一个全连接，不可以这么移除
        #      #    continue
        #     name = k[7:]  # remove `module.` ## 多gpu 训练带moudule默认参数名字,预训练删除
        #     new_state_dict[name] = v
        # model_dict.update(new_state_dict)
        # model.load_state_dict(model_dict)

        # model.load_state_dict(checkpoint['model'])
        model.load_state_dict(checkpoint['model_state'])  # state_dict, model_state
        self.K_subject = checkpoint['K_subject']
        self.P_subject = checkpoint['P_subject']
        self.V_subject = checkpoint['V_subject']
        model.to(torch.device(self._config.device))
        model.eval()
        return model


    def detect_faces(self, image: np.ndarray) -> List[Face]:
        return self._landmark_estimator.detect_faces(image)

    def estimate_gaze(self, image: np.ndarray, face: Face) -> None:  # image 包含背景的图像，face只包含人脸的区域
        MODEL3D.estimate_head_pose(image, face, self.camera)  # 通过epnp算法估计旋转向量作为头部姿势
        MODEL3D.compute_3d_pose(face)   # 得到原始相机坐标系下的三维人脸关键点坐标
        MODEL3D.compute_face_eye_centers(face)   # 得到原始相机坐标系下的三维人脸中心坐标

        if self._config.mode == GazeEstimationMethod.MPIIGaze.name:
            for key in self.EYE_KEYS:
                eye = getattr(face, key.name.lower())
                self._head_pose_normalizer.normalize(image, eye)
            self._run_mpiigaze_model(face)
        elif self._config.mode == GazeEstimationMethod.MPIIFaceGaze.name:
            self._head_pose_normalizer.normalize(image, face)  # 获得相机坐标系下的归一化的头部姿势以及图像
            cv2.imwrite("./images/" + 'before_estimate.png', face.normalized_image, [int(cv2.IMWRITE_PNG_COMPRESSION), 0])
            self._run_mpiifacegaze_model(face)

    def _run_mpiigaze_model(self, face: Face) -> None:
        images = []
        head_poses = []
        for key in self.EYE_KEYS:
            eye = getattr(face, key.name.lower())
            image = eye.normalized_image
            normalized_head_pose = eye.normalized_head_rot2d
            if key == FacePartsName.REYE:
                image = image[:, ::-1]
                normalized_head_pose *= np.array([1, -1])
            image = self._transform(image)
            images.append(image)
            head_poses.append(normalized_head_pose)
        images = torch.stack(images)
        head_poses = np.array(head_poses).astype(np.float32)
        head_poses = torch.from_numpy(head_poses)

        device = torch.device(self._config.device)
        with torch.no_grad():
            images = images.to(device)
            head_poses = head_poses.to(device)
            predictions = self._gaze_estimation_model(images, head_poses)  # 模型预测得到视线方向
            predictions = predictions.cpu().numpy()

        for i, key in enumerate(self.EYE_KEYS):
            eye = getattr(face, key.name.lower())
            eye.normalized_gaze_angles = predictions[i]
            if key == FacePartsName.REYE:
                eye.normalized_gaze_angles *= np.array([1, -1])
            eye.angle_to_vector()
            eye.denormalize_gaze_vector()

    def _run_mpiifacegaze_model(self, face: Face) -> None:
        image = self._transform(face.normalized_image).unsqueeze(0)
        device = torch.device(self._config.device)
        with torch.no_grad():
            image = image.to(device)
            # save_image(image, "./images/image.png")
            prediction, _ = self._gaze_estimation_model(image, subject_infos=[self.K_subject, self.V_subject])     # 模型预测得到视线方向
            prediction = prediction.cpu().numpy()
            print(prediction)

        face.normalized_gaze_angles = prediction[0]  # 归一化相机坐标系下的pitch yaw三维视线方向
        face.angle_to_vector()   # 将视线方向转化为三维向量（x,y,z）
        face.denormalize_gaze_vector()   # 将视线方向face.gaze_vector()由归一化相机坐标系转回原始的相机坐标系
