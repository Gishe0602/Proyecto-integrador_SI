# Asistente Inteligente Híbrido para Gestión Segura de Medicamentos

## Requisitos e Instalación

* **Python:** `3.10` o superior (probado en `Python 3.14.3`)
* **Dependencia externa única:** `numpy`

```bash
pip install numpy
```

## Cómo Ejecutar el Prototipo

### 1. Interfaz Web Accesible (Flujo completo integrado)

```bash
python app.py
```

Abrir en el navegador: http://127.0.0.1:8000

> **Opcional — Modo consola interactiva:**
> ```bash
> python app.py --cli
> ```

### 2. Reproducir la Matriz de 12 Pruebas

```bash
python tests/run_12_pruebas.py
```

Al ejecutarse, la suite evalúa los 12 casos (4 normales, 4 límite y 4 adversariales), imprime el resumen en consola (`12/12 aprobadas en v1.1`) y regenera automáticamente:

* `tests/matriz_evaluacion.csv` — Matriz editable con entradas, salidas, evidencia y veredictos.
* `logs/bitacora_auditoria.csv` y `logs/bitacora_auditoria.json` — Trazabilidad de cada evento (`EVT-YYYYMMDD-NNNN`).
* `logs/escalamientos_humanos.json` — Folios de escalamiento (`ESC-YYYYMMDD-NNN`) con prioridad y SLA.
