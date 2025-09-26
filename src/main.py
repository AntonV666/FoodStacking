# # -----------------------------------------------------------------------------
# #   Stacking CLI:
# #   1) extract-features  — собрать фичи на валид/тест сплите из data.yaml (для meta-model)
# #   2) train-meta        — обучить мета-классификатор (accept/reject) по собранным фичам
# #   3) predict           — инференс со стэкингом + сохранение картинок с боксами и YOLO .txt
# # -----------------------------------------------------------------------------

# from __future__ import annotations
# import argparse
# import os
# import json
# from pathlib import Path

# import cv2
# import numpy as np
# import pandas as pd
# import yaml
# from tqdm import tqdm

# from .detectors import YoloDetector
# from .stacking import cluster_predictions, features_from_cluster
# from .utils import load_class_names, read_yolo_labels, yolo_norm_to_xyxy, iou_xyxy
# from .meta_model import train_meta_classifier, load_meta, predict_accept_proba
# from .menu import load_menu_whitelist


# # ============================ ВСПОМОГАТЕЛЬНЫЕ УТИЛИТЫ =========================

# def load_config(path: str) -> dict:
#     """Читает YAML-конфиг проекта."""
#     with open(path, "r", encoding="utf-8") as f:
#         return yaml.safe_load(f)


# def iter_images(path: str):
#     """Итерирует по одному файлу или рекурсивно по папке, отдавая пути изображений."""
#     p = Path(path)
#     exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
#     if p.is_file():
#         if p.suffix.lower() in exts:
#             yield str(p)
#         return
#     if p.is_dir():
#         for q in sorted(p.rglob("*")):
#             if q.suffix.lower() in exts:
#                 yield str(q)


# def get_split_dirs_from_data_yaml(data_yaml_path: str, split: str):
#     """
#     Возвращает (img_dir, lbl_dir) для указанного split ('train'|'val'|'test'),
#     корректно резолвит относительные пути относительно расположения data.yaml.
#     labels/ берём параллельно images/ по стандарту YOLO.
#     """
#     with open(data_yaml_path, "r", encoding="utf-8") as f:
#         data = yaml.safe_load(f)

#     if split not in data:
#         raise KeyError(f"В {data_yaml_path} нет ключа '{split}'. Ожидались ключи 'train'/'val'/'test'.")

#     base = Path(data_yaml_path).parent
#     img_path_raw = Path(str(data[split]))
#     img_dir = img_path_raw if img_path_raw.is_absolute() else (base / img_path_raw)
#     img_dir = img_dir.resolve()

#     # Пытаемся заменить 'images' -> 'labels' в том же дереве
#     parts = list(img_dir.parts)
#     if "images" in parts:
#         idx = parts.index("images")
#         lbl_dir = Path(*parts[:idx], "labels", *parts[idx+1:])
#     else:
#         # Фолбэк на случай нестандартной структуры
#         lbl_dir = base / "labels" / split
#     lbl_dir = lbl_dir.resolve()

#     if not img_dir.exists():
#         raise FileNotFoundError(f"Каталог изображений не найден: {img_dir}")
#     if not lbl_dir.exists():
#         raise FileNotFoundError(f"Каталог лейблов не найден: {lbl_dir}")

#     return img_dir, lbl_dir


# def draw_overlays(image_path: str, records: list, out_dir: str,
#                   thickness: int = 2, font_scale: float = 0.6):
#     """
#     Рисуем поверх изображения боксы и подписи "класс score".
#     records — список словарей с полями: bbox_xyxy, class_name, score.
#     """
#     img = cv2.imread(image_path)
#     if img is None:
#         print(f"[WARN] cannot read image: {image_path}")
#         return

#     for r in records:
#         bbox = r.get("bbox_xyxy")
#         if not bbox:
#             continue
#         x1, y1, x2, y2 = map(int, bbox)
#         label = r.get("class_name", str(r.get("cls", "?")))
#         score = r.get("score", 0.0)
#         txt = f"{label} {score:.2f}"

#         # box
#         cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), thickness)
#         # text bg
#         (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
#         y1_text = max(0, y1 - th - 4)
#         cv2.rectangle(img, (x1, y1_text), (x1 + tw + 4, y1_text + th + 4), (0, 255, 0), -1)
#         # text
#         cv2.putText(img, txt, (x1 + 2, y1_text + th + 2),
#                     cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA)

#     out_dir = Path(out_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)
#     out_path = out_dir / Path(image_path).name
#     cv2.imwrite(str(out_path), img)


# def xyxy_to_yolo(x1, y1, x2, y2, W, H):
#     """Из (x1,y1,x2,y2) → YOLO (xc/W, yc/H, w/W, h/H)."""
#     bw = max(1.0, x2 - x1)
#     bh = max(1.0, y2 - y1)
#     xc = x1 + bw / 2.0
#     yc = y1 + bh / 2.0
#     return xc / W, yc / H, bw / W, bh / H


# def save_yolo_labels(image_path: str, records: list, out_labels_dir: str):
#     """
#     Сохраняем принятые детекции в формате YOLO txt.
#     Один .txt на одно изображение.
#     """
#     img = cv2.imread(image_path)
#     if img is None:
#         print(f"[WARN] cannot read image: {image_path}")
#         return
#     H, W = img.shape[:2]

#     out_dir = Path(out_labels_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)
#     out_txt = out_dir / (Path(image_path).stem + ".txt")

#     lines = []
#     for r in records:
#         bbox = r.get("bbox_xyxy")
#         cls = r.get("cls")
#         if not bbox or cls is None:
#             continue
#         x1, y1, x2, y2 = bbox
#         xc, yc, w, h = xyxy_to_yolo(x1, y1, x2, y2, W, H)
#         cid = int(cls)
#         lines.append(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

#     # даже если пусто — создадим файл (как делает YOLO), но без строк
#     with open(out_txt, "w", encoding="utf-8") as f:
#         f.write("\n".join(lines) + ("\n" if lines else ""))


# # ============================== ЯДРО РАБОЧЕГО КОДА ===========================

# def run_detectors_on_image(
#     img_path: str,
#     detectors: list[YoloDetector],
#     tta_cfg: dict,
#     classes_whitelist: list[int] | None = None
# ):
#     """
#     Запускает все детекторы на одном изображении.
#     Если classes_whitelist задан — передаётся прямо в YOLO.predict (меньше мусора).
#     """
#     im = cv2.imread(img_path)
#     if im is None:
#         raise RuntimeError(f"Cannot read image: {img_path}")
#     H, W = im.shape[:2]

#     all_boxes = []
#     for i, det in enumerate(detectors):
#         preds = det.predict_image(
#             im,
#             model_idx=i,
#             tta_hflip=bool(tta_cfg.get("hflip", False)) if tta_cfg.get("enabled") else False,
#             classes=classes_whitelist
#         )
#         all_boxes.extend(preds)

#     return im, (H, W), all_boxes


# def build_features_for_image(
#     img_path: str,
#     detectors: list[YoloDetector],
#     cfg: dict,
#     names_map: dict[int, str],
#     classes_whitelist: list[int] | None = None,
#     label_dir: str | None = None,
# ):
#     """
#     Возвращает (feats, clusters) по изображению.
#     Если указан label_dir — заполняет таргеты (y_accept, true_cls) для обучения meta-model.
#     """
#     im, (H, W), all_boxes = run_detectors_on_image(
#         img_path, detectors, cfg.get("tta", {}), classes_whitelist=classes_whitelist
#     )
#     # кластеризация боксов разных моделей
#     iou_thr = float(cfg["stacking"].get("iou_match_threshold", 0.5))
#     clusters = cluster_predictions(all_boxes, iou_thr)
#     for c in clusters:
#         c.image_path = img_path
#         c.image_hw = (H, W)

#     feats = [features_from_cluster(c) for c in clusters]

#     # если это этап сборки фичей под мета-модель — добавим таргеты по GT
#     if label_dir:
#         label_txt = Path(label_dir) / (Path(img_path).stem + ".txt")
#         gts = []
#         for cls, x, y, w, h in read_yolo_labels(str(label_txt)):
#             x1, y1, x2, y2 = yolo_norm_to_xyxy(x, y, w, h, W, H)
#             gts.append((cls, np.array([x1, y1, x2, y2], dtype=float)))

#         for f, c in zip(feats, clusters):
#             rep = c.boxes[c.rep_idx]
#             rep_arr = np.array([rep.x1, rep.y1, rep.x2, rep.y2], dtype=float)
#             best_iou = 0.0
#             best_gt_cls = None
#             for g_cls, g_box in gts:
#                 if g_cls != c.consensus_cls:
#                     continue
#                 i = iou_xyxy(rep_arr, g_box)
#                 if i > best_iou:
#                     best_iou = i
#                     best_gt_cls = g_cls
#             f.true_cls = best_gt_cls
#             f.y_accept = int(best_iou >= 0.5 and best_gt_cls is not None)

#     return feats, clusters


# # ================================= КОМАНДЫ CLI ===============================

# def cmd_extract_features(args):
#     """
#     Сбор признаков для обучения meta-model:
#     - читает сплит из data.yaml,
#     - прогоняет ансамбль, делает кластеризацию,
#     - считает фичи + таргеты (сопоставляя с GT),
#     - сохраняет parquet.
#     """
#     cfg = load_config(args.config)
#     names = load_class_names(cfg["data_yaml"])

#     # Пути берём из data.yaml (стандарт YOLO)
#     img_dir, lbl_dir = get_split_dirs_from_data_yaml(cfg["data_yaml"], split=args.split)
#     print(f"[INFO] split={args.split}")
#     print(f"[INFO] images: {img_dir}")
#     print(f"[INFO] labels: {lbl_dir}")

#     # Детекторы (устройство — из CLI)
#     device = args.device
#     detectors = [
#         YoloDetector(m["path"], imgsz=m["imgsz"], conf=m.get("conf", 0.1), device=device)
#         for m in cfg["models"]
#     ]

#     img_list = list(iter_images(str(img_dir)))
#     if not img_list:
#         print(f"[WARN] Нет изображений в: {img_dir}")
#         return

#     # Меню-вайтлист (если включён) — можно указать дату через --date
#     classes_whitelist = None
#     menu_cfg = cfg.get("menu_whitelist", {})
#     if menu_cfg.get("enabled") and args.date:
#         whitelist_by_day = load_menu_whitelist(
#             excel_path=menu_cfg["excel_path"],
#             date_column=menu_cfg.get("date_column", "Date"),
#             class_name_column=menu_cfg.get("class_name_column"),
#             class_id_column=menu_cfg.get("class_id_column"),
#         )
#         wset = whitelist_by_day.get(args.date, set())
#         if wset:
#             if isinstance(next(iter(wset)), str):  # имена -> id
#                 name2id = {v: k for k, v in names.items()}
#                 classes_whitelist = sorted({name2id[n] for n in wset if n in name2id})
#             else:
#                 classes_whitelist = sorted({int(i) for i in wset})

#     # Сбор фич
#     rows = []
#     for img_path in tqdm(img_list, desc="Extract"):
#         feats, _ = build_features_for_image(
#             img_path, detectors, cfg, names_map=names,
#             classes_whitelist=classes_whitelist, label_dir=str(lbl_dir)
#         )
#         for f in feats:
#             rows.append({
#                 "image_path": f.image_path,
#                 "w_norm": f.w_norm, "h_norm": f.h_norm, "area_norm": f.area_norm,
#                 "consensus_cls": f.consensus_cls, "agree_count": f.agree_count,
#                 "conf_0": f.conf_0, "conf_1": f.conf_1, "conf_2": f.conf_2,
#                 "has_0": f.has_0, "has_1": f.has_1, "has_2": f.has_2,
#                 "iou_01": f.iou_01, "iou_02": f.iou_02, "iou_12": f.iou_12,
#                 "same_01": f.same_01, "same_02": f.same_02, "same_12": f.same_12,
#                 "y_accept": f.y_accept, "true_cls": f.true_cls
#             })

#     if not rows:
#         print("[WARN] Не удалось собрать фичи: ни один кластер не сформирован.")
#     out_path = args.out or f"./out/features_{args.split}.parquet"
#     Path(out_path).parent.mkdir(parents=True, exist_ok=True)
#     pd.DataFrame(rows).to_parquet(out_path, index=False)
#     print("✓ Saved features:", out_path, "| rows:", len(rows))


# def cmd_train_meta(args):
#     """
#     Обучение мета-модели (accept/reject) по parquet-файлу с фичами.
#     """
#     df = pd.read_parquet(args.features)
#     # Берём только примеры, где известен таргет
#     df = df.dropna(subset=["y_accept"])
#     out = args.out
#     Path(out).parent.mkdir(parents=True, exist_ok=True)
#     train_meta_classifier(df, out)
#     print("✓ Meta-model saved:", out)


# def apply_menu_whitelist(consensus_cls, names_map, whitelist_set):
#     """
#     Проверяет, входит ли consensus_cls в whitelist.
#     whitelist_set может содержать имена или id (на входе).
#     """
#     if not whitelist_set:
#         return True
#     if isinstance(next(iter(whitelist_set)), str):  # набор имён
#         name2id = {v: k for k, v in names_map.items()}
#         allowed_ids = {name2id[n] for n in whitelist_set if n in name2id}
#     else:  # набор id
#         allowed_ids = set(int(i) for i in whitelist_set)
#     return consensus_cls in allowed_ids


# def cmd_predict(args):
#     """
#     Инференс со стэкингом:
#     - много моделей → боксы → кластеризация,
#     - majority vote и/или meta-model,
#     - опциональное меню-ограничение,
#     - сохранение JSON, визуализаций и YOLO .txt.
#     """
#     cfg = load_config(args.config)
#     names = load_class_names(cfg["data_yaml"])

#     # Детекторы (device из CLI)
#     device = args.device
#     detectors = [
#         YoloDetector(m["path"], imgsz=m["imgsz"], conf=m.get("conf", 0.1), device=device)
#         for m in cfg["models"]
#     ]

#     # Меню-вайтлист (опционально)
#     menu_cfg = cfg.get("menu_whitelist", {})
#     whitelist_by_day = {}
#     if menu_cfg.get("enabled"):
#         whitelist_by_day = load_menu_whitelist(
#             excel_path=menu_cfg["excel_path"],
#             date_column=menu_cfg.get("date_column", "Date"),
#             class_name_column=menu_cfg.get("class_name_column"),
#             class_id_column=menu_cfg.get("class_id_column")
#         )
#     selected_day = args.date
#     whitelist_set = whitelist_by_day.get(selected_day, set()) if menu_cfg.get("enabled") else set()

#     # Раннее сужение классов на уровне детектора (ускоряет и чистит мусор)
#     classes_whitelist = None
#     if whitelist_set:
#         if isinstance(next(iter(whitelist_set)), str):
#             name2id = {v: k for k, v in names.items()}
#             classes_whitelist = sorted({name2id[n] for n in whitelist_set if n in name2id})
#         else:
#             classes_whitelist = sorted({int(i) for i in whitelist_set})

#     # Мета-модель
#     use_meta = bool(cfg["stacking"].get("use_meta", False))
#     meta_bundle = None
#     accept_thr = float(cfg["stacking"].get("accept_threshold", 0.8))
#     if use_meta:
#         try:
#             meta_bundle = load_meta(cfg["stacking"]["meta_model_path"])
#         except FileNotFoundError:
#             print(f"[WARN] Meta-model not found. Falling back to majority-vote.")
#             use_meta = False

#     min_agree = int(cfg["stacking"].get("min_agree", 2))
#     abstain_on_disagreement = bool(cfg["stacking"].get("abstain_on_disagreement", True))

#     # Переопределение IoU порога кластеризации через CLI (опционально)
#     if args.cluster_iou is not None:
#         cfg["stacking"]["iou_match_threshold"] = float(args.cluster_iou)

#     img_list = list(iter_images(args.images))
#     if not img_list:
#         print(f"[WARN] Нет изображений по пути: {args.images}")
#         return

#     # папки вывода
#     Path(args.out).parent.mkdir(parents=True, exist_ok=True)
#     Path(args.out_vis).mkdir(parents=True, exist_ok=True)
#     Path(args.out_labels).mkdir(parents=True, exist_ok=True)

#     all_json = []

#     for img_path in tqdm(img_list, desc="Predict"):
#         feats, clusters = build_features_for_image(
#             img_path, detectors, cfg, names_map=names,
#             classes_whitelist=classes_whitelist, label_dir=None
#         )

#         # фрейм признаков (для meta-model)
#         df = pd.DataFrame([{
#             "image_path": f.image_path,
#             "w_norm": f.w_norm, "h_norm": f.h_norm, "area_norm": f.area_norm,
#             "consensus_cls": f.consensus_cls, "agree_count": f.agree_count,
#             "conf_0": f.conf_0, "conf_1": f.conf_1, "conf_2": f.conf_2,
#             "has_0": f.has_0, "has_1": f.has_1, "has_2": f.has_2,
#             "iou_01": f.iou_01, "iou_02": f.iou_02, "iou_12": f.iou_12,
#             "same_01": f.same_01, "same_02": f.same_02, "same_12": f.same_12
#         } for f in feats])

#         per_image_records_for_viz = []
#         decisions = []

#         for idx, (c, frow) in enumerate(zip(clusters, feats)):
#             # 1) Меню-ограничение (если включено)
#             if menu_cfg.get("enabled") and not apply_menu_whitelist(c.consensus_cls, names, whitelist_set):
#                 decisions.append({"image_path": img_path, "decision": "reject_menu", "cls": None, "score": 0.0})
#                 continue

#             # 2) Majority vote: требуемое число согласных моделей
#             if c.agree_count < min_agree:
#                 if abstain_on_disagreement and not use_meta:
#                     decisions.append({"image_path": img_path, "decision": "reject_disagree", "cls": None, "score": 0.0})
#                     continue
#                 # если meta включена — пусть она решает, не отбрасываем заранее

#             # 3) Meta-model
#             if use_meta and len(df) > 0:
#                 p = predict_accept_proba(meta_bundle, pd.DataFrame([df.iloc[idx]]) )[0]
#                 if p >= accept_thr:
#                     decisions.append({"image_path": img_path, "decision": "accept", "cls": c.consensus_cls, "score": float(p)})
#                 else:
#                     decisions.append({"image_path": img_path, "decision": "reject_meta", "cls": None, "score": float(p)})
#             else:
#                 # Без меты — принимаем (если прошли п.1–2)
#                 confs = [x for x in [frow.conf_0, frow.conf_1, frow.conf_2] if x > 0]
#                 score = float(np.mean(confs)) if confs else 0.0
#                 decisions.append({"image_path": img_path, "decision": "accept", "cls": c.consensus_cls, "score": score})

#         # Сбор JSON + списки для визуализации и .txt
#         for c, d in zip(clusters, decisions):
#             if d["cls"] is None:
#                 all_json.append({
#                     "image_path": img_path,
#                     "decision": d["decision"],
#                     "cls": None,
#                     "class_name": None,
#                     "score": float(d["score"])
#                 })
#                 continue

#             rep = c.boxes[c.rep_idx]
#             rec = {
#                 "image_path": img_path,
#                 "decision": d["decision"],
#                 "cls": int(d["cls"]),
#                 "class_name": names.get(int(d["cls"]), str(d["cls"])),
#                 "score": float(d["score"]),
#                 "bbox_xyxy": [float(rep.x1), float(rep.y1), float(rep.x2), float(rep.y2)],
#                 "agree_count": int(c.agree_count)
#             }
#             all_json.append(rec)
#             per_image_records_for_viz.append(rec)

#         # Сохранение артефактов как у YOLO
#         draw_overlays(
#             image_path=img_path,
#             records=per_image_records_for_viz,
#             out_dir=args.out_vis,
#             thickness=args.thickness,
#             font_scale=args.font_scale
#         )
#         save_yolo_labels(
#             image_path=img_path,
#             records=per_image_records_for_viz,
#             out_labels_dir=args.out_labels
#         )

#     # JSON со всеми решениями
#     with open(args.out, "w", encoding="utf-8") as f:
#         json.dump(all_json, f, ensure_ascii=False, indent=2)
#     print(f"✓ Saved predictions: {args.out} | rows: {len(all_json)}")
#     print(f"✓ Visuals: {args.out_vis}")
#     print(f"✓ Labels:  {args.out_labels}")


# # =============================== ОПРЕДЕЛЕНИЕ CLI =============================

# def build_argparser():
#     ap = argparse.ArgumentParser("food-stacking")
#     sub = ap.add_subparsers(dest="cmd", required=True)

#     # extract-features (пути берём из data.yaml)
#     ex = sub.add_parser("extract-features", help="Собрать фичи на указанном сплите (train/val/test) из data.yaml")
#     ex.add_argument("--config", default="config.yaml")
#     ex.add_argument("--split", choices=["train", "val", "test"], default="val",
#                     help="Какой сплит брать из data.yaml (по умолчанию val)")
#     ex.add_argument("--out", default=None, help="Куда сохранить parquet (по умолчанию ./out/features_<split>.parquet)")
#     ex.add_argument("--device", default="cpu", help="Устройство для инференса: cpu | cuda:0 | cuda:1 ...")
#     ex.add_argument("--date", default=None, help="Дата (YYYY-MM-DD) — для фильтрации по меню при сборе фич (опция)")
#     ex.set_defaults(func=cmd_extract_features)

#     # train-meta
#     tm = sub.add_parser("train-meta", help="Обучить мета-модель")
#     tm.add_argument("--features", default="./out/features_val.parquet")
#     tm.add_argument("--out", default="./out/meta_model.joblib")
#     tm.set_defaults(func=cmd_train_meta)

#     # predict
#     pr = sub.add_parser("predict", help="Инференс со стэкингом + сохранение картинок и .txt как у YOLO")
#     pr.add_argument("--config", default="config.yaml")
#     pr.add_argument("--images", required=True, help="Путь к папке или одному файлу с изображениями")
#     pr.add_argument("--out", default="./out/preds/preds.json", help="Куда сохранить JSON с решениями")
#     pr.add_argument("--out_vis", default="./out/preds/images", help="Куда сохранить картинки с боксами")
#     pr.add_argument("--out_labels", default="./out/preds/labels", help="Куда сохранить YOLO .txt")
#     pr.add_argument("--date", default=None, help="Дата для меню-вайтлиста (YYYY-MM-DD)")
#     pr.add_argument("--device", default="cpu", help="Устройство для инференса: cpu | cuda:0 | cuda:1 ...")
#     pr.add_argument("--cluster_iou", type=float, default=None, help="Переопределить IoU кластеризации (иначе из config)")
#     pr.add_argument("--thickness", type=int, default=2, help="Толщина линий боксов на визуализации")
#     pr.add_argument("--font_scale", type=float, default=0.6, help="Размер шрифта подписей на визуализации")
#     pr.set_defaults(func=cmd_predict)

#     return ap


# def main():
#     ap = build_argparser()
#     args = ap.parse_args()
#     args.func(args)


# if __name__ == "__main__":
#     main()


# src/main.py
# -----------------------------------------------------------------------------
#   Стекинг. CLI с тремя командами:
#   1) extract-features  — собрать фичи на валид. сплите для обучения мета-модели
#   2) train-meta        — обучить мета-классификатор (accept/reject)
#   3) predict           — инференс со стэкингом + СОХРАНЕНИЕ КАРТИНОК С БОКСАМИ
# -----------------------------------------------------------------------------

import argparse
import os
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from .detectors import YoloDetector
from .stacking import cluster_predictions, features_from_cluster
from .utils import load_class_names, read_yolo_labels, yolo_norm_to_xyxy, iou_xyxy
from .meta_model import train_meta_classifier, load_meta, predict_accept_proba
from .menu import load_menu_whitelist


# ----------------------------- УТИЛИТЫ ---------------------------------------

def get_split_dirs_from_data_yaml(data_yaml_path: str, split: str):
    """
    Возвращает (img_dir, lbl_dir) для указанного split ('train'|'val'|'test'),
    корректно резолвит относительные пути относительно расположения data.yaml.
    labels/ берём параллельно images/ по стандарту YOLO.
    """
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if split not in data:
        raise KeyError(f"В {data_yaml_path} нет ключа '{split}'. Ожидались 'train'/'val'/'test'.")

    base = Path(data_yaml_path).parent
    img_path_raw = Path(str(data[split]))
    img_dir = img_path_raw if img_path_raw.is_absolute() else (base / img_path_raw)
    img_dir = img_dir.resolve()

    # Пытаемся заменить 'images' -> 'labels' в том же дереве
    parts = list(img_dir.parts)
    if "images" in parts:
        idx = parts.index("images")
        lbl_dir = Path(*parts[:idx], "labels", *parts[idx+1:])
    else:
        # Фолбэк: data/labels/<split>
        lbl_dir = base / "labels" / split
    lbl_dir = lbl_dir.resolve()

    if not img_dir.exists():
        raise FileNotFoundError(f"Каталог изображений не найден: {img_dir}")
    if not lbl_dir.exists():
        raise FileNotFoundError(f"Каталог лейблов не найден: {lbl_dir}")

    return img_dir, lbl_dir

def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def iter_images(path: str):
    """Поддержка папки и одиночного файла. Возвращает пути к изображениям."""
    p = Path(path)
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    if p.is_file():
        if p.suffix.lower() in exts:
            yield str(p)
        return
    if p.is_dir():
        for q in sorted(p.rglob("*")):
            if q.suffix.lower() in exts:
                yield str(q)


def draw_overlays(image_path: str, records: list, out_dir: str,
                  thickness: int = 2, font_scale: float = 0.6):
    """
    Рисуем поверх изображения боксы и подписи "класс score".
    records — список словарей с полями: bbox_xyxy, class_name, score.
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"[WARN] cannot read image: {image_path}")
        return
    for r in records:
        if r.get("bbox_xyxy") is None:
            continue
        x1, y1, x2, y2 = map(int, r["bbox_xyxy"])
        label = r.get("class_name", str(r.get("cls", "?")))
        score = r.get("score", 0.0)
        txt = f"{label} {score:.2f}"

        # box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), thickness)
        # text bg
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        y1_text = max(0, y1 - th - 4)
        cv2.rectangle(img, (x1, y1_text), (x1 + tw + 4, y1_text + th + 4), (0, 255, 0), -1)
        # text
        cv2.putText(img, txt, (x1 + 2, y1_text + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / Path(image_path).name
    cv2.imwrite(str(out_path), img)


def xyxy_to_yolo(x1, y1, x2, y2, W, H):
    """Из (x1,y1,x2,y2) → YOLO (xc/W, yc/H, w/W, h/H)."""
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    xc = x1 + bw / 2.0
    yc = y1 + bh / 2.0
    return xc / W, yc / H, bw / W, bh / H


def save_yolo_labels(image_path: str, records: list, out_labels_dir: str, names_map: dict):
    """
    Сохраняем принятые детекции в формате YOLO txt.
    Один .txt на одно изображение.
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"[WARN] cannot read image: {image_path}")
        return
    H, W = img.shape[:2]

    out_dir = Path(out_labels_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_txt = out_dir / (Path(image_path).stem + ".txt")

    lines = []
    for r in records:
        if r.get("bbox_xyxy") is None or r.get("cls") is None:
            continue
        x1, y1, x2, y2 = r["bbox_xyxy"]
        xc, yc, w, h = xyxy_to_yolo(x1, y1, x2, y2, W, H)
        cid = int(r["cls"])
        lines.append(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

    # даже если пусто — создадим файл (как делает YOLO), но без строк
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))


# ------------------------- ОСНОВНАЯ ЛОГИКА -----------------------------------


def run_detectors_on_image(img_path: str, detectors, tta_cfg):
    im = cv2.imread(img_path)
    if im is None:
        raise RuntimeError(f"Cannot read image: {img_path}")
    H, W = im.shape[:2]
    all_boxes = []
    for i, det in enumerate(detectors):
        preds = det.predict_image(
            im,
            model_idx=i,
            tta_hflip=bool(tta_cfg.get("hflip", False)) if tta_cfg.get("enabled") else False
        )
        all_boxes.extend(preds)
    return im, (H, W), all_boxes


def build_features_for_image(img_path, detectors, cfg, names_map, label_dir=None):
    im, (H, W), all_boxes = run_detectors_on_image(img_path, detectors, cfg.get("tta", {}))
    clusters = cluster_predictions(all_boxes, cfg["stacking"]["iou_match_threshold"])
    for c in clusters:
        c.image_path = img_path
        c.image_hw = (H, W)

    feats = [features_from_cluster(c) for c in clusters]

    # GT только для обучения мета-модели (extract-features)
    if label_dir:
        label_txt = Path(label_dir) / (Path(img_path).stem + ".txt")
        gts = []
        for cls, x, y, w, h in read_yolo_labels(str(label_txt)):
            x1, y1, x2, y2 = yolo_norm_to_xyxy(x, y, w, h, W, H)
            gts.append((cls, np.array([x1, y1, x2, y2], dtype=float)))

        for f, c in zip(feats, clusters):
            rep = c.boxes[c.rep_idx]
            rep_arr = np.array([rep.x1, rep.y1, rep.x2, rep.y2], dtype=float)
            best_iou = 0.0
            best_gt_cls = None
            for g_cls, g_box in gts:
                if g_cls != c.consensus_cls:
                    continue
                i = iou_xyxy(rep_arr, g_box)
                if i > best_iou:
                    best_iou = i
                    best_gt_cls = g_cls
            f.true_cls = best_gt_cls
            f.y_accept = int(best_iou >= 0.5 and best_gt_cls is not None)

    return feats, clusters


# ----------------------------- КОМАНДЫ ---------------------------------------


def cmd_extract_features(args):
    cfg = load_config(args.config)
    names = load_class_names(cfg["data_yaml"])

    # 1) Пути берём из data.yaml
    img_dir, lbl_dir = get_split_dirs_from_data_yaml(cfg["data_yaml"], split=args.split)
    print(f"[INFO] split={args.split}")
    print(f"[INFO] images: {img_dir}")
    print(f"[INFO] labels: {lbl_dir}")

    # 2) Детекторы
    detectors = [YoloDetector(m["path"], imgsz=m["imgsz"], conf=m.get("conf", 0.1), device="cpu")
                 for m in cfg["models"]]

    # 3) Список картинок
    img_list = list(iter_images(str(img_dir)))
    if not img_list:
        print(f"[WARN] Нет изображений в: {img_dir}")
        return

    # 4) Сбор фич
    rows = []
    for img_path in tqdm(img_list, desc="Extract"):
        feats, _ = build_features_for_image(
            img_path, detectors, cfg, names_map=names, label_dir=str(lbl_dir)
        )
        for f in feats:
            rows.append({
                "image_path": f.image_path,
                "w_norm": f.w_norm, "h_norm": f.h_norm, "area_norm": f.area_norm,
                "consensus_cls": f.consensus_cls, "agree_count": f.agree_count,
                "conf_0": f.conf_0, "conf_1": f.conf_1, "conf_2": f.conf_2,
                "has_0": f.has_0, "has_1": f.has_1, "has_2": f.has_2,
                "iou_01": f.iou_01, "iou_02": f.iou_02, "iou_12": f.iou_12,
                "same_01": f.same_01, "same_02": f.same_02, "same_12": f.same_12,
                "y_accept": f.y_accept, "true_cls": f.true_cls
            })

    # 5) Куда сохранять
    out_path = args.out or f"./out/features_{args.split}.parquet"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    # 6) Сохранение
    df = pd.DataFrame(rows)
    df.to_parquet(out_path, index=False)
    print("✓ Saved features:", out_path, "| rows:", len(df))


def cmd_train_meta(args):
    df = pd.read_parquet(args.features)
    df = df.dropna(subset=["y_accept"])
    out = args.out
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    train_meta_classifier(df, out)
    print("✓ Meta-model saved:", out)


def apply_menu_whitelist(consensus_cls, names_map, whitelist_set):
    if not whitelist_set:
        return True
    # Если whitelist содержит имена
    if isinstance(next(iter(whitelist_set)), str):
        name2id = {v: k for k, v in names_map.items()}
        allowed_ids = {name2id[n] for n in whitelist_set if n in name2id}
    else:
        allowed_ids = whitelist_set
    return consensus_cls in allowed_ids


def cmd_predict(args):
    cfg = load_config(args.config)
    names = load_class_names(cfg["data_yaml"])

    # Загрузка детекторов (CPU по умолчанию; при необходимости можно поменять на cuda:0)
    device = "cpu"
    detectors = [YoloDetector(m["path"], imgsz=m["imgsz"], conf=m.get("conf", 0.1), device=device)
                 for m in cfg["models"]]

    # Меню-вайтлист (опционально)
    menu_cfg = cfg.get("menu_whitelist", {})
    whitelist_by_day = {}
    if menu_cfg.get("enabled"):
        whitelist_by_day = load_menu_whitelist(
            excel_path=menu_cfg["excel_path"],
            date_column=menu_cfg.get("date_column", "Date"),
            class_name_column=menu_cfg.get("class_name_column"),
            class_id_column=menu_cfg.get("class_id_column")
        )
    selected_day = args.date
    whitelist_set = whitelist_by_day.get(selected_day, set()) if menu_cfg.get("enabled") else set()

    # Мета-модель (если включена)
    use_meta = bool(cfg["stacking"].get("use_meta", False))
    meta_bundle = None
    if use_meta:
        try:
            meta_bundle = load_meta(cfg["stacking"]["meta_model_path"])
            accept_thr = float(cfg["stacking"].get("accept_threshold", 0.8))
        except FileNotFoundError:
            print(f"[WARN] Meta-model not found. Falling back to majority-vote.")
            use_meta = False

    min_agree = int(cfg["stacking"].get("min_agree", 2))
    abstain_on_disagreement = bool(cfg["stacking"].get("abstain_on_disagreement", True))

    img_list = list(iter_images(args.images))
    if not img_list:
        print(f"[WARN] Нет изображений по пути: {args.images}")
        return

    # директории вывода
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_vis).mkdir(parents=True, exist_ok=True)
    Path(args.out_labels).mkdir(parents=True, exist_ok=True)

    all_json = []
    for img_path in tqdm(img_list, desc="Predict"):
        feats, clusters = build_features_for_image(img_path, detectors, cfg, names_map=names, label_dir=None)

        # подготовим фрейм фич (для меты)
        df = pd.DataFrame([{
            "image_path": f.image_path,
            "w_norm": f.w_norm, "h_norm": f.h_norm, "area_norm": f.area_norm,
            "consensus_cls": f.consensus_cls, "agree_count": f.agree_count,
            "conf_0": f.conf_0, "conf_1": f.conf_1, "conf_2": f.conf_2,
            "has_0": f.has_0, "has_1": f.has_1, "has_2": f.has_2,
            "iou_01": f.iou_01, "iou_02": f.iou_02, "iou_12": f.iou_12,
            "same_01": f.same_01, "same_02": f.same_02, "same_12": f.same_12
        } for f in feats])

        # принятия/отклонения
        per_image_records_for_viz = []
        decisions = []
        for idx, (c, frow) in enumerate(zip(clusters, feats)):
            # 1) Меню-вайтлист
            if menu_cfg.get("enabled") and not apply_menu_whitelist(c.consensus_cls, names, whitelist_set):
                decisions.append({"image_path": img_path, "decision": "reject_menu", "cls": None, "score": 0.0})
                continue

            # 2) Majority vote минимум согласия
            if c.agree_count < min_agree:
                if abstain_on_disagreement and not use_meta:
                    decisions.append({"image_path": img_path, "decision": "reject_disagree", "cls": None, "score": 0.0})
                    continue

            # 3) Мета-классификатор (если включён)
            if use_meta:
                p = predict_accept_proba(meta_bundle, pd.DataFrame([df.iloc[idx]]) )[0]
                if p >= accept_thr:
                    decisions.append({"image_path": img_path, "decision": "accept", "cls": c.consensus_cls, "score": float(p)})
                else:
                    decisions.append({"image_path": img_path, "decision": "reject_meta", "cls": None, "score": float(p)})
            else:
                # Без меты — принимаем, если прошли пункты выше
                score = float(np.mean([x for x in [frow.conf_0, frow.conf_1, frow.conf_2] if x > 0])) if any([frow.conf_0, frow.conf_1, frow.conf_2]) else 0.0
                decisions.append({"image_path": img_path, "decision": "accept", "cls": c.consensus_cls, "score": score})

        # Сбор JSON + списки для визуализации и .txt
        for c, d in zip(clusters, decisions):
            if d["cls"] is None:
                all_json.append({
                    "image_path": img_path,
                    "decision": d["decision"],
                    "cls": None,
                    "class_name": None,
                    "score": float(d["score"])
                })
                continue

            rep = c.boxes[c.rep_idx]
            rec = {
                "image_path": img_path,
                "decision": d["decision"],
                "cls": int(d["cls"]),
                "class_name": names.get(int(d["cls"]), str(d["cls"])),
                "score": float(d["score"]),
                "bbox_xyxy": [float(rep.x1), float(rep.y1), float(rep.x2), float(rep.y2)],
                "agree_count": int(c.agree_count)
            }
            all_json.append(rec)
            per_image_records_for_viz.append(rec)

        # --- РИСУЕМ И СОХРАНЯЕМ КАК У YOLO ---
        # 1) картинка с боксами (даже если нет принятых — сохраним оригинал без боксов)
        draw_overlays(image_path=img_path, records=per_image_records_for_viz, out_dir=args.out_vis,
                      thickness=args.thickness, font_scale=args.font_scale)
        # 2) YOLO txt метки (только для принятых)
        save_yolo_labels(image_path=img_path, records=per_image_records_for_viz,
                         out_labels_dir=args.out_labels, names_map=names)

    # JSON со всеми решениями
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_json, f, ensure_ascii=False, indent=2)
    print(f"✓ Saved predictions: {args.out} | rows: {len(all_json)}")
    print(f"✓ Visuals: {args.out_vis}")
    print(f"✓ Labels:  {args.out_labels}")


# --------------------------- АРГУМЕНТЫ CLI -----------------------------------


def build_argparser():
    ap = argparse.ArgumentParser("food-stacking")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # extract-features (пути берём из data.yaml, поэтому --images/--labels не нужны)
    ex = sub.add_parser("extract-features", help="Собрать фичи на указанном сплите (train/val/test) из data.yaml")
    ex.add_argument("--config", default="config.yaml")
    ex.add_argument("--split", choices=["train", "val", "test"], default="val",
                    help="Какой сплит брать из data.yaml (по умолчанию val)")
    ex.add_argument("--out", default=None, help="Куда сохранить parquet (по умолчанию ./out/features_<split>.parquet)")
    ex.set_defaults(func=cmd_extract_features)


    # train-meta
    tm = sub.add_parser("train-meta", help="Обучить мета-модель")
    tm.add_argument("--features", default="./out/features_val.parquet")
    tm.add_argument("--out", default="./out/meta_model.joblib")
    tm.set_defaults(func=cmd_train_meta)

    # predict + визуальный вывод как в YOLO
    pr = sub.add_parser("predict", help="Инференс со стэкингом + Сохранение картинок и .txt как у YOLO")
    pr.add_argument("--config", default="config.yaml")
    pr.add_argument("--images", required=True, help="Путь к папке или одному файлу")
    pr.add_argument("--out", default="./out/preds/preds.json", help="Куда сохранить JSON с решениями")
    pr.add_argument("--out_vis", default="./out/preds/images", help="Куда сохранить картинки с боксами")
    pr.add_argument("--out_labels", default="./out/preds/labels", help="Куда сохранить YOLO .txt")
    pr.add_argument("--date", default=None, help="Дата для меню-вайтлиста (YYYY-MM-DD)")
    pr.add_argument("--thickness", type=int, default=2, help="Толщина линий боксов")
    pr.add_argument("--font_scale", type=float, default=0.6, help="Размер шрифта подписей")
    pr.set_defaults(func=cmd_predict)

    return ap


def main():
    ap = build_argparser()
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
