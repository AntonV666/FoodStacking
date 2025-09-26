# # src/utils.py

# from __future__ import annotations
# import os
# from pathlib import Path
# from typing import List, Tuple, Dict, Optional, Sequence
# import yaml
# import numpy as np

# # ------------------------------
# # data.yaml utils
# # ------------------------------

# def load_class_names(data_yaml_path: str) -> Dict[int, str]:
#     """
#     Читает names из data.yaml и возвращает словарь {class_id: class_name}.
#     Валидирует базовые вещи.
#     """
#     p = Path(data_yaml_path)
#     if not p.exists():
#         raise FileNotFoundError(f"data.yaml не найден: {p}")
#     with p.open("r", encoding="utf-8") as f:
#         data = yaml.safe_load(f) or {}

#     names_raw = data.get("names")
#     if names_raw is None:
#         raise ValueError(f"В {p} отсутствует ключ 'names'.")

#     if isinstance(names_raw, dict):
#         id2name = {int(k): str(v) for k, v in names_raw.items()}
#     else:
#         id2name = {i: str(n) for i, n in enumerate(list(names_raw))}

#     # (опционально) сверка с nc
#     nc = data.get("nc")
#     if isinstance(nc, int) and nc != len(id2name):
#         # предупреждаем мягко, не падаем
#         print(f"[WARN] nc={nc} в {p}, но names={len(id2name)}. Использую names как источник истины.")

#     # базовая валидация
#     if len(id2name) == 0:
#         raise ValueError(f"Список классов пуст в {p}")

#     return id2name


# # ------------------------------
# # geometry / IoU
# # ------------------------------

# def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
#     """
#     IoU для двух боксов в формате [x1, y1, x2, y2].
#     Возвращает float в [0..1].
#     """
#     # гарантируем тип
#     a = np.asarray(a, dtype=float)
#     b = np.asarray(b, dtype=float)

#     x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
#     x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
#     iw = max(0.0, x2 - x1); ih = max(0.0, y2 - y1)
#     inter = iw * ih
#     area_a = max(0.0, (a[2] - a[0])) * max(0.0, (a[3] - a[1]))
#     area_b = max(0.0, (b[2] - b[0])) * max(0.0, (b[3] - b[1]))
#     union = area_a + area_b - inter
#     return float(inter / union) if union > 0 else 0.0


# def iou_matrix_xyxy(A: np.ndarray, B: np.ndarray) -> np.ndarray:
#     """
#     Пакетно считает IoU между множеством боксов A (N,4) и B (M,4).
#     Возвращает (N, M) матрицу.
#     """
#     if A.size == 0 or B.size == 0:
#         return np.zeros((A.shape[0], B.shape[0]), dtype=float)

#     A = A.astype(float, copy=False)
#     B = B.astype(float, copy=False)

#     # Раскладываем и считаем попарно (векторизация)
#     x1 = np.maximum(A[:, None, 0], B[None, :, 0])
#     y1 = np.maximum(A[:, None, 1], B[None, :, 1])
#     x2 = np.minimum(A[:, None, 2], B[None, :, 2])
#     y2 = np.minimum(A[:, None, 3], B[None, :, 3])

#     iw = np.clip(x2 - x1, 0.0, None)
#     ih = np.clip(y2 - y1, 0.0, None)
#     inter = iw * ih

#     area_A = np.clip((A[:, 2] - A[:, 0]), 0.0, None) * np.clip((A[:, 3] - A[:, 1]), 0.0, None)
#     area_B = np.clip((B[:, 2] - B[:, 0]), 0.0, None) * np.clip((B[:, 3] - B[:, 1]), 0.0, None)
#     union = area_A[:, None] + area_B[None, :] - inter
#     iou = np.where(union > 0, inter / union, 0.0)
#     return iou


# # ------------------------------
# # YOLO labels I/O
# # ------------------------------

# def read_yolo_labels(txt_path: str) -> List[Tuple[int, float, float, float, float]]:
#     """
#     Возвращает список (cls, x, y, w, h) в нормированных координатах [0..1].
#     Пустые/битые/вне диапазона строки игнорируются.
#     """
#     items: List[Tuple[int, float, float, float, float]] = []
#     try:
#         with open(txt_path, "r", encoding="utf-8") as f:
#             for line in f:
#                 parts = line.strip().split()
#                 if len(parts) < 5:
#                     continue
#                 try:
#                     cls = int(parts[0])
#                     x, y, w, h = map(float, parts[1:5])
#                     # фильтрация по диапазону
#                     if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
#                         continue
#                     items.append((cls, x, y, w, h))
#                 except Exception:
#                     continue
#     except FileNotFoundError:
#         pass
#     return items


# def write_yolo_labels(txt_path: str, items: Sequence[Tuple[int, float, float, float, float]]) -> None:
#     """
#     Записывает список (cls, x, y, w, h) в YOLO-формате (нормированные координаты).
#     Папки создаются автоматически.
#     """
#     Path(txt_path).parent.mkdir(parents=True, exist_ok=True)
#     with open(txt_path, "w", encoding="utf-8") as f:
#         for cls, x, y, w, h in items:
#             f.write(f"{int(cls)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")


# # ------------------------------
# # coords conversions
# # ------------------------------

# def yolo_norm_to_xyxy(x: float, y: float, w: float, h: float, W: int, H: int):
#     """
#     Преобразует нормированные YOLO (x,y,w,h) -> абсолютные [x1,y1,x2,y2] в пикселях.
#     Гарантирует выход в [0..W/H].
#     """
#     xc = float(x) * W
#     yc = float(y) * H
#     bw = float(w) * W
#     bh = float(h) * H
#     x1 = max(0.0, xc - bw / 2.0)
#     y1 = max(0.0, yc - bh / 2.0)
#     x2 = min(float(W), xc + bw / 2.0)
#     y2 = min(float(H), yc + bh / 2.0)
#     return [x1, y1, x2, y2]


# def xyxy_to_yolo_norm(x1: float, y1: float, x2: float, y2: float, W: int, H: int, eps: float = 1e-6):
#     """
#     Абсолютные XYXY -> нормированные YOLO (x,y,w,h) в [0..1], с клипами и eps.
#     """
#     x1 = float(np.clip(x1, 0, W)); y1 = float(np.clip(y1, 0, H))
#     x2 = float(np.clip(x2, 0, W)); y2 = float(np.clip(y2, 0, H))
#     bw = max(eps, x2 - x1)
#     bh = max(eps, y2 - y1)
#     xc = (x1 + x2) / 2.0
#     yc = (y1 + y2) / 2.0
#     x = float(np.clip(xc / W, 0.0, 1.0))
#     y = float(np.clip(yc / H, 0.0, 1.0))
#     w = float(np.clip(bw / W, 0.0, 1.0))
#     h = float(np.clip(bh / H, 0.0, 1.0))
#     return (x, y, w, h)


# # ------------------------------
# # menu helper (опционально)
# # ------------------------------

# def filter_class_ids_by_menu(
#     id2name: Dict[int, str],
#     allowed_names: Optional[Sequence[str]] = None,
#     allowed_ids: Optional[Sequence[int]] = None,
# ) -> Optional[List[int]]:
#     """
#     Возвращает whitelist class_id по меню (по names или по id).
#     Если меню не задано -> None (означает "не фильтровать").
#     """
#     if allowed_ids:
#         return sorted(set(int(i) for i in allowed_ids if int(i) in id2name))
#     if allowed_names:
#         name2id = {v: k for k, v in id2name.items()}
#         ids = [name2id[n] for n in allowed_names if n in name2id]
#         return sorted(set(ids))
#     return None


# src/utils.py
import os
import yaml
import numpy as np
from typing import List, Tuple, Dict

def load_class_names(data_yaml_path: str) -> Dict[int, str]:
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if isinstance(data.get("names"), dict):
        names = {int(k): v for k, v in data["names"].items()}
    else:
        names = {i: n for i, n in enumerate(data["names"])}
    return names

def iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    # a, b: [x1,y1,x2,y2]
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1); ih = max(0.0, y2 - y1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return float(inter/ua) if ua > 0 else 0.0

def read_yolo_labels(txt_path: str) -> List[Tuple[int, float, float, float, float]]:
    """
    Возвращает список аннотаций из YOLO txt: (cls, x, y, w, h) в нормированных координатах [0..1].
    Пустые/битые строки — игнорируем.
    """
    items = []
    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    cls = int(parts[0])
                    x, y, w, h = map(float, parts[1:5])
                    items.append((cls, x, y, w, h))
                except:
                    continue
    except FileNotFoundError:
        pass
    return items

def yolo_norm_to_xyxy(x, y, w, h, W, H):
    xc = x * W; yc = y * H
    bw = w * W; bh = h * H
    x1 = max(0.0, xc - bw/2); y1 = max(0.0, yc - bh/2)
    x2 = min(W, xc + bw/2);   y2 = min(H, yc + bh/2)
    return [x1, y1, x2, y2]
