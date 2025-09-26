# src/stacking.py
import numpy as np
from typing import List, Dict, Tuple
from collections import Counter, defaultdict
from .types import BBox, Cluster, Features
from .utils import iou_xyxy

def cluster_predictions(all_boxes: List[BBox], iou_thr: float) -> List[Cluster]:
    """
    Простая жадная кластеризация боксов разных моделей по IoU.
    Берём боксы, отсортированные по conf, и либо присоединяем к существующему кластеру (по IoU с его репрезентативным),
    либо создаём новый.
    """
    clusters: List[Cluster] = []
    if not all_boxes:
        return clusters

    # сортировка по убыванию уверенности
    all_boxes_sorted = sorted(all_boxes, key=lambda b: b.conf, reverse=True)

    for b in all_boxes_sorted:
        b_arr = np.array([b.x1, b.y1, b.x2, b.y2], dtype=float)
        placed = False
        for c in clusters:
            rep = c.boxes[c.rep_idx]
            rep_arr = np.array([rep.x1, rep.y1, rep.x2, rep.y2], dtype=float)
            if iou_xyxy(b_arr, rep_arr) >= iou_thr:
                c.boxes.append(b)
                # Если наш бокс увереннее репа — делаем его репом
                if b.conf > rep.conf:
                    c.rep_idx = len(c.boxes) - 1
                placed = True
                break
        if not placed:
            clusters.append(Cluster(
                boxes=[b],
                rep_idx=0,
                consensus_cls=b.cls,
                agree_count=1,
                image_path="",     # заполним снаружи
                image_hw=(0,0)     # заполним снаружи
            ))

    # Считаем consensus по классу и agree_count
    for c in clusters:
        cls_list = [bb.cls for bb in c.boxes]
        cnt = Counter(cls_list)
        consensus_cls, agree = cnt.most_common(1)[0]
        c.consensus_cls = consensus_cls
        c.agree_count = agree

    return clusters

def pairwise_iou_for_models(c: Cluster) -> Tuple[float, float, float, int, int, int, float, float, float]:
    """
    Возвращает (iou_01, iou_02, iou_12, same_01, same_02, same_12, conf_0, conf_1, conf_2)
    где 0/1/2 — индексы моделей (если бокса из модели нет в кластере — conf=0 и same=0).
    """
    m2box = {}
    for b in c.boxes:
        # берём самый уверенный бокс от каждой модели
        if b.model_idx not in m2box or b.conf > m2box[b.model_idx].conf:
            m2box[b.model_idx] = b

    def get(model_idx):
        return m2box.get(model_idx, None)

    b0, b1, b2 = get(0), get(1), get(2)

    def iou_or0(a, b):
        if a is None or b is None: return 0.0
        return iou_xyxy(np.array([a.x1,a.y1,a.x2,a.y2]), np.array([b.x1,b.y1,b.x2,b.y2]))

    def same_or0(a, b):
        if a is None or b is None: return 0
        return int(a.cls == b.cls)

    i01 = iou_or0(b0, b1)
    i02 = iou_or0(b0, b2)
    i12 = iou_or0(b1, b2)

    s01 = same_or0(b0, b1)
    s02 = same_or0(b0, b2)
    s12 = same_or0(b1, b2)

    c0 = b0.conf if b0 else 0.0
    c1 = b1.conf if b1 else 0.0
    c2 = b2.conf if b2 else 0.0

    return i01, i02, i12, s01, s02, s12, c0, c1, c2

def features_from_cluster(c: Cluster) -> Features:
    H, W = c.image_hw
    rep = c.boxes[c.rep_idx]
    w = max(1.0, rep.x2 - rep.x1)
    h = max(1.0, rep.y2 - rep.y1)
    w_norm = float(w / max(1.0, W))
    h_norm = float(h / max(1.0, H))
    area_norm = float((w * h) / max(1.0, W*H))

    i01, i02, i12, s01, s02, s12, c0, c1, c2 = pairwise_iou_for_models(c)
    has0 = int(any(bb.model_idx == 0 for bb in c.boxes))
    has1 = int(any(bb.model_idx == 1 for bb in c.boxes))
    has2 = int(any(bb.model_idx == 2 for bb in c.boxes))

    return Features(
        image_path=c.image_path,
        w_norm=w_norm, h_norm=h_norm, area_norm=area_norm,
        consensus_cls=c.consensus_cls, agree_count=c.agree_count,
        conf_0=c0, conf_1=c1, conf_2=c2,
        has_0=has0, has_1=has1, has_2=has2,
        iou_01=i01, iou_02=i02, iou_12=i12,
        same_01=s01, same_02=s02, same_12=s12
    )
