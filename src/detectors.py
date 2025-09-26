# # src/detectors.py

# from __future__ import annotations
# from ultralytics import YOLO
# import torch
# import cv2
# import numpy as np
# from typing import List, Optional, Sequence
# from .types import BBox


# class YoloDetector:
#     """
#     Обёртка над Ultralytics YOLO с:
#       - фиксированным device и режимом eval,
#       - опциональным fp16 на CUDA,
#       - TTA (горизонтальный флип),
#       - пробросом iou/max_det/classes для гибкости.
#     """

#     def __init__(
#         self,
#         model_path: str,
#         imgsz: int = 640,
#         conf: float = 0.1,
#         device: str = "cpu",          # "cpu" | "cuda:0"
#         fp16: Optional[bool] = None,  # None => авто: True для CUDA, False для CPU
#     ):
#         try:
#             self.model = YOLO(model_path)
#         except Exception as e:
#             raise RuntimeError(f"Не удалось загрузить модель по пути '{model_path}': {e}")

#         self.imgsz = int(imgsz)
#         self.conf = float(conf)

#         # Настройка устройства и режима
#         self.device = device
#         self._is_cuda = isinstance(device, str) and device.startswith("cuda")
#         self.fp16 = bool(fp16) if fp16 is not None else bool(self._is_cuda)

#         # Перемещаем веса (ускоряет множественные вызовы)
#         try:
#             self.model.to(self.device)
#         except Exception:
#             # Ultralytics сам умеет размещать на устройстве в .predict(device=...),
#             # но .to() полезен, когда модель используется многократно.
#             pass

#         # Eval-режим — на всякий случай (Ultralytics делает это сам, но явно — безопаснее)
#         try:
#             nn = getattr(self.model, "model", None)
#             if nn is not None and hasattr(nn, "eval"):
#                 nn.eval()
#         except Exception:
#             pass

#     def _predict_once(
#         self,
#         image_bgr: np.ndarray,
#         iou: float,
#         max_det: int,
#         classes: Optional[Sequence[int]],
#         agnostic_nms: bool,
#     ) -> List[BBox]:
#         # Валидация входного изображения
#         if image_bgr is None or not hasattr(image_bgr, "shape") or image_bgr.ndim != 3:
#             return []
#         if image_bgr.dtype != np.uint8:
#             image_bgr = image_bgr.astype(np.uint8, copy=False)
#         if image_bgr.shape[2] == 4:  # RGBA → BGR
#             image_bgr = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)
#         if not image_bgr.flags["C_CONTIGUOUS"]:
#             image_bgr = np.ascontiguousarray(image_bgr)

#         with torch.no_grad():
#             res = self.model.predict(
#                 source=image_bgr,
#                 imgsz=self.imgsz,
#                 conf=self.conf,
#                 iou=iou,
#                 max_det=max_det,
#                 classes=list(classes) if classes is not None else None,
#                 agnostic_nms=agnostic_nms,
#                 device=self.device,
#                 verbose=False,
#                 half=self.fp16,
#             )[0]

#         out: List[BBox] = []
#         boxes = res.boxes
#         if boxes is None or len(boxes) == 0:
#             return out

#         # Извлекаем сразу в numpy (без лишних аллокаций в цикле)
#         xyxy = boxes.xyxy.cpu().numpy()
#         cls = boxes.cls.cpu().numpy().astype(int)
#         conf = boxes.conf.cpu().numpy().astype(float)

#         for i in range(xyxy.shape[0]):
#             x1, y1, x2, y2 = map(float, xyxy[i])
#             out.append(BBox(x1=x1, y1=y1, x2=x2, y2=y2, cls=int(cls[i]), conf=float(conf[i])))
#         return out

#     def predict_image(
#         self,
#         image_bgr: np.ndarray,
#         model_idx: int,
#         tta_hflip: bool = False,
#         iou: float = 0.7,                     # NMS IoU для этой модели (локально)
#         max_det: int = 300,
#         classes: Optional[Sequence[int]] = None,  # whitelist классов (например, по меню)
#         agnostic_nms: bool = False,
#     ) -> List[BBox]:
#         """
#         Возвращает список BBox в координатах исходного изображения.
#         Если включён tta_hflip — добавляет предсказания с флипа.
#         """
#         H, W = image_bgr.shape[:2]
#         preds_all: List[BBox] = []

#         # Основной прогон
#         preds_all.extend(self._predict_once(
#             image_bgr=image_bgr,
#             iou=iou, max_det=max_det, classes=classes, agnostic_nms=agnostic_nms
#         ))

#         # TTA: горизонтальный флип
#         if tta_hflip:
#             flip = cv2.flip(image_bgr, 1)
#             preds_flip = self._predict_once(
#                 image_bgr=flip,
#                 iou=iou, max_det=max_det, classes=classes, agnostic_nms=agnostic_nms
#             )
#             # Отразим координаты обратно
#             for b in preds_flip:
#                 b.x1, b.x2 = W - b.x2, W - b.x1
#             preds_all.extend(preds_flip)

#         # Проставим model_idx (который вы используете дальше в стэкинге)
#         for b in preds_all:
#             b.model_idx = model_idx

#         return preds_all



# src/detectors.py
from ultralytics import YOLO
import cv2
import numpy as np
from typing import List, Dict, Any, Tuple
from .types import BBox

class YoloDetector:
    """
    Обёртка над Ultralytics YOLO для единого интерфейса.
    Позволяет работать на CPU и с лёгкой TTA (hflip).
    """
    def __init__(self, model_path: str, imgsz: int = 640, conf: float = 0.1, device: str = "cpu"):
        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.conf = conf
        self.device = device

    def predict_image(self, image_bgr: np.ndarray, model_idx: int, tta_hflip: bool = False) -> List[BBox]:
        H, W = image_bgr.shape[:2]
        preds_all = []

        def run_once(img):
            res = self.model.predict(source=img, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
            boxes = res.boxes
            out = []
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy().tolist()  # [x1,y1,x2,y2]
                cls  = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                out.append(BBox(x1=xyxy[0], y1=xyxy[1], x2=xyxy[2], y2=xyxy[3], cls=cls, conf=conf, model_idx=model_idx))
            return out

        preds_all.extend(run_once(image_bgr))

        if tta_hflip:
            flip = cv2.flip(image_bgr, 1)
            preds_flip = run_once(flip)
            # Возвращаем координаты к исходному фрейму
            for b in preds_flip:
                # Зеркалим обратно по X
                b.x1, b.x2 = W - b.x2, W - b.x1
            preds_all.extend(preds_flip)

        return preds_all
