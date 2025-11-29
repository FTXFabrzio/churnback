# AndesTel Hogar Churn API

Backend en FastAPI para exponer un modelo de predicción de baja de clientes de AndesTel Hogar y un script simple para reentrenar el pipeline con nuevos datos.

## Requisitos
- Python 3.10+ (recomendado)

## Instalación y ejecución local
1) Crear y activar un entorno virtual
```bash
python -m venv .venv
.\.venv\Scripts\activate
# En Linux/macOS: source .venv/bin/activate
```

2) Instalar dependencias
```bash
pip install -r requirements.txt
```

3) Variables de entorno  
Copiar `.env.example` a `.env` y ajustar si es necesario:
```
MODEL_PATH=models/modelo_baja_andestel_pipeline.pkl
RELOAD_MODEL_ON_EACH_REQUEST=false
```

4) Colocar el modelo entrenado  
Copiar tu archivo `modelo_baja_andestel_pipeline.pkl` dentro de `models/`.

5) Ejecutar la API
```bash
uvicorn main:app --reload
```

## Endpoints
- `GET /health` → `{"status": "ok"}`
- `POST /predict`  
  Body de ejemplo:
  ```json
  {
    "genero": "Masculino",
    "adulto_mayor": "No",
    "pareja": "Si",
    "dependientes": "No",
    "lineas_multiples": "No",
    "distrito": "Lima",
    "tipo_contrato": "Mensual",
    "facturacion_sin_papel": "Si",
    "metodo_pago": "Tarjeta",
    "canal_contratacion": "Web",
    "servicio_telefonia": "Si",
    "internet": "Fibra",
    "seguridad_en_linea": "No",
    "copia_respaldo": "No",
    "proteccion_equipos": "No",
    "soporte_tecnico": "Si",
    "streaming_tv": "No",
    "streaming_peliculas": "Si",
    "descuento_reciente": "No",
    "antiguedad_meses": 8,
    "cargo_mensual": 130.5,
    "cargos_acumulados": 1024.0,
    "num_tickets_ult_90d": 4,
    "uso_streaming_horas_sem": 10.5,
    "riesgo_morosidad": 2
  }
  ```

## Reentrenar el modelo
1) Colocar el CSV en `data/andestel_hogar_churn_es_v2.csv`. Debe contener las columnas de features más `id_cliente` y `baja`.
2) Ejecutar:
```bash
python train_model.py
```
3) El pipeline actualizado se guarda en `models/modelo_baja_andestel_pipeline.pkl` y se imprimen métricas básicas (accuracy y ROC-AUC sobre el mismo conjunto de entrenamiento).

## Despliegue en Railway/Render
- Comando de inicio:  
  `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Configurar la variable de entorno `MODEL_PATH` apuntando al `.pkl` en el servicio.

## Estructura
- `main.py` → aplicación FastAPI
- `models.py` → modelos Pydantic de entrada/salida
- `service.py` → carga del pipeline y lógica de predicción
- `train_model.py` → script de entrenamiento/reentrenamiento
- `data/` → carpeta para datasets de entrenamiento
- `models/` → carpeta para el archivo `.pkl`
