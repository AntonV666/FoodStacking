# src/menu.py
import pandas as pd
from typing import Dict, Set, Optional
from datetime import datetime

def load_menu_whitelist(
    excel_path: str,
    date_column: str = "Date",
    class_name_column: Optional[str] = "ClassName",
    class_id_column: Optional[str] = None
) -> Dict[str, Set]:
    """
    Загружает Excel и возвращает словарь: 'YYYY-MM-DD' -> set(классов).
    Можно указывать имена или id. Если оба столбца есть — используем id.
    """
    df = pd.read_excel(excel_path)
    if class_id_column and class_id_column in df.columns:
        df = df[[date_column, class_id_column]].dropna()
        df[class_id_column] = df[class_id_column].astype(int)
        mapping = {}
        for d, grp in df.groupby(date_column):
            key = pd.to_datetime(d).strftime("%Y-%m-%d")
            mapping[key] = set(grp[class_id_column].tolist())
        return mapping

    assert class_name_column in df.columns, "Нет колонок ClassName/ClassID в меню.xlsx"
    df = df[[date_column, class_name_column]].dropna()
    mapping = {}
    for d, grp in df.groupby(date_column):
        key = pd.to_datetime(d).strftime("%Y-%m-%d")
        mapping[key] = set(map(str, grp[class_name_column].tolist()))
    return mapping
