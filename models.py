from pydantic import BaseModel


class Cliente(BaseModel):
    genero: str
    adulto_mayor: str
    pareja: str
    dependientes: str
    lineas_multiples: str
    distrito: str
    tipo_contrato: str
    facturacion_sin_papel: str
    metodo_pago: str
    canal_contratacion: str
    servicio_telefonia: str
    internet: str
    seguridad_en_linea: str
    copia_respaldo: str
    proteccion_equipos: str
    soporte_tecnico: str
    streaming_tv: str
    streaming_peliculas: str
    descuento_reciente: str
    antiguedad_meses: float
    cargo_mensual: float
    cargos_acumulados: float
    num_tickets_ult_90d: float
    uso_streaming_horas_sem: float
    riesgo_morosidad: float


class PrediccionResponse(BaseModel):
    prob_baja: float
    pred_baja: int
    umbral: float
    riesgo: str
    factores: list[str]
