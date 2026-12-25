from typing import List

import dlib
import numpy as np
import yacs.config

from ..common import Face


class LandmarkEstimator:
    def __init__(self, config: yacs.config.CfgNode):
        self.mode = config.face_detector.mode
        if self.mode == 'dlib':
            self.detector = dlib.get_frontal_face_detector()
            self.predictor = dlib.shape_predictor(
                config.face_detector.dlib.model)
        else:
            raise ValueError

    def detect_faces(self, image: np.ndarray) -> List[Face]:
        if self.mode == 'dlib':
            return self._detect_faces_dlib(image)
        else:
            raise ValueError

    def _detect_faces_dlib(self, image: np.ndarray) -> List[Face]:
        # dlib on Windows can crash on the negative stride of a reversed channel view.
        rgb_image = np.ascontiguousarray(image[:, :, ::-1])
        bboxes = self.detector(rgb_image, 0)
        detected = []
        for bbox in bboxes:
            predictions = self.predictor(rgb_image, bbox)
            landmarks = np.array([(pt.x, pt.y) for pt in predictions.parts()],
                                 dtype=float)
            bbox = np.array([[bbox.left(), bbox.top()],
                             [bbox.right(), bbox.bottom()]],
                            dtype=float)
            detected.append(Face(bbox, landmarks))
        return detected
