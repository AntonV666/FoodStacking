# src/types.py
from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Tuple

@dataclass
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float
    cls: int
    conf: float
    model_idx: int  # из какой модели пришёл

@dataclass
class Cluster:
    # Объединение близких боксов разных моделей
    boxes: List[BBox]
    rep_idx: int              # индекс "репрезентативного" бокса в .boxes (например, с макс conf)
    consensus_cls: int        # класс по majority vote
    agree_count: int          # сколько моделей согласны по классу
    image_path: str
    image_hw: Tuple[int, int] # (h, w)

@dataclass
class Features:
    # Фичи для мета-модели по одному кластеру
    image_path: str
    w_norm: float
    h_norm: float
    area_norm: float
    consensus_cls: int
    agree_count: int
    conf_0: float
    conf_1: float
    conf_2: float
    has_0: int
    has_1: int
    has_2: int
    iou_01: float
    iou_02: float
    iou_12: float
    same_01: int
    same_02: int
    same_12: int
    # Таргеты (заполняются только при обучении мета-модели)
    y_accept: Optional[int] = None
    true_cls: Optional[int] = None
