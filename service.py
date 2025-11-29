import os
from functools import lru_cache
from typing import List

import joblib
import pandas as pd
from dotenv import load_dotenv

from models import Cliente, PrediccionResponse

load_dotenv()


def _str_to_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y"}


FEATURE_COLUMNS = [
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
    "antiguedad_meses",
    "cargo_mensual",
    "cargos_acumulados",
    "num_tickets_ult_90d",
    "uso_streaming_horas_sem",
    "riesgo_morosidad",
]

MODEL_PATH = os.getenv("MODEL_PATH", "models/modelo_baja_andestel_pipeline.pkl")
RELOAD_MODEL_ON_EACH_REQUEST = _str_to_bool(
    os.getenv("RELOAD_MODEL_ON_EACH_REQUEST"), default=False
)
UMBRAL = 0.5


def load_model():
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def _cached_model():
    return load_model()


def _get_model():
    if RELOAD_MODEL_ON_EACH_REQUEST:
        return load_model()
    return _cached_model()


def predecir_baja(cliente: Cliente) -> PrediccionResponse:
    df = pd.DataFrame([cliente.dict()])[FEATURE_COLUMNS]
    model = _get_model()
    prob_baja = float(model.predict_proba(df)[0, 1])
    pred_baja = int(prob_baja >= UMBRAL)

    factores: List[str] = []
    if cliente.tipo_contrato == "Mensual":
        factores.append("Contrato mensual")
    if cliente.internet == "Fibra":
        factores.append("Internet Fibra")
    if cliente.num_tickets_ult_90d >= 3:
        factores.append("Muchos tickets en los últimos 90 días")
    if cliente.antiguedad_meses < 12:
        factores.append("Poca antigüedad en el servicio")
    if cliente.cargo_mensual > 120:
        factores.append("Cargo mensual elevado")
    if cliente.riesgo_morosidad >= 2:
        factores.append("Riesgo de morosidad medio/alto")

    riesgo = "ALTO" if pred_baja == 1 else "BAJO"

    return PrediccionResponse(
        prob_baja=prob_baja,
        pred_baja=pred_baja,
        umbral=UMBRAL,
        riesgo=riesgo,
        factores=factores,
    )
