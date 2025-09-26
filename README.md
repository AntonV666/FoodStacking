# 🍱 FoodStacking  
**Ансамбли моделей YOLO + мета-модель для распознавания блюд на подносах**

---

## 📌 Что это
**FoodStacking** — это система для надёжного распознавания блюд в столовой.  
Она использует **ансамбль моделей YOLO** и дополнительную **мета-модель**, чтобы:  
- минимизировать ошибки (ошибок быть не должно вообще);  
- отбраковывать сомнительные предсказания;  
- учитывать *меню на день* (чтобы модель не предсказывала блюда, которых нет в продаже).  

---

## ⚙️ Режимы работы

В `config.yaml` блок **stacking**:

```yaml
stacking:
  iou_match_threshold: 0.5     # IoU для объединения боксов
  min_agree: 2                 # минимум моделей для majority
  use_meta: false              # ← включить/выключить мета-модель
  meta_model_path: "./out/meta_model.joblib"
  accept_threshold: 0.80       # порог уверенности для мета-модели
  abstain_on_disagreement: true
```

### 🔹 Majority vote
- Работает по правилу большинства: если ≥2 модели согласны по классу → принимаем результат.  
- Надёжно, но иногда допускает спорные случаи.

### 🔹 Meta-model
- Отдельный ML-классификатор (LightGBM/LogReg).  
- Анализирует предсказания всех YOLO и решает: принять, отклонить, «воздержаться».  
- Работает только после обучения (см. ниже).

---

## 🧑‍🏫 Обучение мета-модели

1. Сначала извлекаем признаки с валидационной выборки:
```bash
python -m src.main extract-features \
  --config config.yaml \
  --split val \
  --out ./out/features_val.parquet
```

2. Затем обучаем мета-модель:
```bash
python -m src.main train-meta \
  --features ./out/features_val.parquet \
  --out ./out/meta_model.joblib
```

3. В `config.yaml` включаем:
```yaml
use_meta: true
```

---

## 📂 Структура проекта

```
FoodStacking/
│
├── config.yaml             # настройки ансамбля и мета-модели
├── src/
│   ├── main.py             # CLI: predict / extract-features / train-meta
│   ├── detectors.py        # обертка над YOLO
│   ├── meta_model.py       # обучение/загрузка мета-модели
│   ├── stacking.py         # логика объединения предсказаний
│   ├── utils.py            # утилиты (IoU, парсинг labels, yaml)
│   ├── types.py            # dataclasses для BBox / Cluster / Features
│   └── menu.py             # фильтрация по меню (опция)
│
├── models/                 # веса YOLO (3 модели best.pt)
├── menu/                   # Excel с меню по дням
├── out/                    # артефакты (json, картинки, мета-модель)
│   ├── preds/
│   └── meta_model.joblib
├── inbox/                  # входные фото (для тестового режима)
└── data/                   # датасет (YOLO-структура)
```

---

## 🗂 Опция: меню по дням

Можно подключить Excel-файл с меню (`menu/menu.xlsx`).  
- Каждый лист/таблица = один день;  
- Каждая строка = блюдо, доступное в этот день.  

В `config.yaml`:

```yaml
menu:
  use_menu: true
  path: "./menu/menu.xlsx"
```

📌 Если `use_menu = true`, то модель будет предсказывать **только блюда из меню**.  
Это резко снижает количество ошибок (например, не предскажет «суп», если в этот день он не продаётся).

---

## 🚀 Быстрый старт (варианты работы на выбор: или режим голосования или с мета моделью) 

```bash
# Тестовый прогон (majority vote), без meta-модели (режим голосования)
python -m src.main predict --config config.yaml --images ./inbox --out ./out/preds/preds.json

# Подключение мета-модели + инференс
python -m src.main extract-features --config config.yaml --split val --out ./out/features_val.parquet
python -m src.main train-meta --features ./out/features_val.parquet --out ./out/meta_model.joblib
python -m src.main predict --config config.yaml --images ./inbox --out ./out/preds/preds.json
```

---

## 🔍 Тестовый режим (локальная проверка)

1. Положите несколько фото подносов в папку `./inbox`.  
2. Запустите инференс:

```bash
python -m src.main predict \
  --config config.yaml \
  --images ./inbox \
  --out ./out/preds/preds.json
```

2.1. При запуске с опцией "меню", нужно вводить дату:

```bash
python -m src.main predict \
  --config config.yaml \
  --images ./inbox \
  --out ./out/preds/preds.json \
  --date 2025-09-26
```

Результат:
- `out/preds/preds.json` — все предсказания в JSON;  
- `out/preds/images/<файл>.jpg` — фото с отрисованными bbox и классами;  
- `out/preds/labels/<файл>.txt` — YOLO-аннотации.

---

## 🏭 Рабочий режим (подключение на сервере)

1. Скопируйте проект `FoodStacking` на сервер (например, `/var/ai_kassa/stacking/`).  
2. В папке `/var/ai_kassa/models/` разместите 3 модели ансамбля:
   ```
   /var/ai_kassa/models/yolo11m_best.pt
   /var/ai_kassa/models/yolo11l_best.pt
   /var/ai_kassa/models/yolo8m_best.pt
   ```
3. Подготовьте и обучите `meta_model` (см. выше).  
   Скопируйте `meta_model.joblib` в `./out/`.  
4. В `config.yaml` укажите пути к моделям и включите:
   ```yaml
   use_meta: true
   ```
5. Подключите инференс в основной пайплайн:  
   - раньше использовалась одна YOLO (`best.pt`),  
   - теперь вызывается **FoodStacking** (ансамбль + мета).  
```

---

## 🤝 Интеграция с `/var/ai_kassa`

1. Заказчик должен заменить у себя в `main.py` путь к YOLO-модели:
   ```python
   # было:
   model = YOLO("/var/ai_kassa/models/best.pt")

   # стало:
   python -m src.main predict \
       --config /var/ai_kassa/stacking/config.yaml \
       --images <путь_к_папке_с_фото_от_камеры> \
       --out /var/ai_kassa/out/preds.json
   ```
2. Все результаты (JSON + изображения с bbox) будут складываться в `/var/ai_kassa/out/`.  

3. При необходимости можно включить фильтрацию по меню (`menu.xlsx`).  

---

## ❓ FAQ

**Нужна ли мета-модель?**  
- Для продакшена — да, она значительно уменьшает ошибки.  

**Зачем нужна мета-модель?**  
- Это «умный фильтр», который на табличных признаках (уверенности, IoU, согласие моделей, размер бокса и т.п.) решает, доверять ли предсказанию. Снижает ложные ответы по сравнению с простым majority. 

**Можно ли оставить только majority vote?**  
- Да, если `use_meta=false`.  

**Ансамбль — это один .pt файл?**  
- Нет. Это список моделей в config.yaml. Предсказания согласуются на уровне кода, а не внутри одного .pt. 

**Можно работать только с одной моделью?**  
- Да. Укажите один элемент в models, поставьте min_agree: 1. Позже добавите 2–3-ю модель без изменения интерфейса. 

**Что если блюда в меню меняются ежедневно?**  
- Загружайте обновлённый `menu.xlsx` каждый день → система автоматически учтёт актуальное меню.  
