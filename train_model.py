import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/andestel_hogar_churn_es_v2.csv")
MODEL_OUTPUT = Path("models/modelo_baja_andestel_pipeline.pkl")

COLUMNAS_NUMERICAS = [
    "antiguedad_meses",
    "cargo_mensual",
    "cargos_acumulados",
    "num_tickets_ult_90d",
    "uso_streaming_horas_sem",
    "riesgo_morosidad",
]

COLUMNAS_CATEGORICAS = [
    "genero",
    "adulto_mayor",
    "pareja",
    "dependientes",
    "lineas_multiples",
    "distrito",
    "tipo_contrato",
    "facturacion_sin_papel",
    "metodo_pago",
    "canal_contratacion",
    "servicio_telefonia",
    "internet",
    "seguridad_en_linea",
    "copia_respaldo",
    "proteccion_equipos",
    "soporte_tecnico",
    "streaming_tv",
    "streaming_peliculas",
    "descuento_reciente",
]

FEATURE_COLUMNS = COLUMNAS_CATEGORICAS + COLUMNAS_NUMERICAS


def cargar_datos(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo {csv_path}")
    return pd.read_csv(csv_path)


def preparar_datos(df: pd.DataFrame):
    if "baja" not in df.columns:
        raise ValueError("El dataset debe contener la columna 'baja'")

    y = (
        df["baja"]
        .astype(str)
        .str.lower()
        .map({"si": 1, "sí": 1, "s\u00ed": 1, "yes": 1, "no": 0})
        .astype(int)
    )

    X = df[FEATURE_COLUMNS].copy()
    return X, y


def crear_pipeline():
    transformador_numerico = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    transformador_categorico = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocesador = ColumnTransformer(
        transformers=[
            ("num", transformador_numerico, COLUMNAS_NUMERICAS),
            ("cat", transformador_categorico, COLUMNAS_CATEGORICAS),
        ]
    )

    modelo = LogisticRegression(max_iter=1000, class_weight="balanced")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocesador),
            ("model", modelo),
        ]
    )
    return pipeline


def entrenar_guardar_modelo():
    df = cargar_datos(DATA_PATH)
    X, y = preparar_datos(df)

    pipeline = crear_pipeline()
    pipeline.fit(X, y)

    preds = pipeline.predict(X)
    probs = pipeline.predict_proba(X)[:, 1]

    accuracy = accuracy_score(y, preds)
    roc_auc = roc_auc_score(y, probs)

    MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_OUTPUT)

    print("Modelo entrenado y guardado en:", MODEL_OUTPUT)
    print(f"Accuracy (train): {accuracy:.4f}")
    print(f"ROC-AUC (train): {roc_auc:.4f}")


if __name__ == "__main__":
    entrenar_guardar_modelo()
