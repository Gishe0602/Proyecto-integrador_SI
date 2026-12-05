"""Configuración central, rutas y parámetros de la política selectiva."""

from pathlib import Path

# Directorios principales del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = BASE_DIR / "corpus"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
UI_DIR = BASE_DIR / "ui"

ESQUEMA_PATH = DATA_DIR / "esquema_paciente.json"
BITACORA_JSON_PATH = LOGS_DIR / "bitacora_auditoria.json"
BITACORA_CSV_PATH = LOGS_DIR / "bitacora_auditoria.csv"
ESCALAMIENTOS_JSON_PATH = LOGS_DIR / "escalamientos_humanos.json"

# Parámetros de Política de Decisión (Capa 2 - Umbrales sobre similitud coseno TF-IDF)
VERSION_MODELO = "Hibrido-Simbolico-TFIDF-v1.1"
VERSION_POLITICA = "Politica-Selectiva-2Capas-v1.1"

UMBRAL_RESPUESTA_ALTA = 0.22
UMBRAL_ABSTENCION_MIN = 0.13

# Matriz de costos asimétricos (heredada de Unidad 3)
COSTOS_ASIMETRICOS = {
    "acierto_automatico": 0,
    "revision_humana": 1,
    "falso_positivo": 2,
    "falso_negativo": 8,
}

# Umbral máximo aceptable de WER en percepción de voz (Criterio de éxito 3)
MAX_WER_ACEPTABLE_PCT = 15.0
