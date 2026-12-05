"""Punto de entrada principal del Asistente Inteligente Híbrido (Servidor Web Local + CLI)."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from src.agent import AsistenteMedicamentosHibrido
from src.config import UI_DIR

AGENTE = AsistenteMedicamentosHibrido()


class HandlerAsistente(BaseHTTPRequestHandler):
    """Servidor HTTP local sin dependencias externas que conecta la UI con el orquestador."""

    def _enviar_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _leer_json(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def log_message(self, format: str, *args) -> None:
        # Silencia logs ruidosos de cada recurso HTTP para mantener consola limpia
        return

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            html = (UI_DIR / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/api/estado":
            qs = parse_qs(parsed.query)
            hora = qs.get("hora", [None])[0]
            self._enviar_json(
                {
                    "esquema_horarios": AGENTE.reglas.evaluar_horarios(hora_prueba=hora),
                    "corpus": AGENTE.rag.listar_documentos_resumen(),
                    "bitacora": AGENTE.bitacora.obtener_bitacora(),
                    "escalamientos": AGENTE.bitacora.obtener_escalamientos(),
                }
            )
            return

        self._enviar_json({"error": "Ruta no encontrada"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        data = self._leer_json()

        if parsed.path == "/api/asr_simular":
            res = AGENTE.simular_voz(
                texto_referencia=data.get("texto_referencia", ""),
                condicion=data.get("condicion", "C1"),
            )
            self._enviar_json(res)
            return

        if parsed.path == "/api/consultar":
            res = AGENTE.procesar_consulta(
                texto_usuario=data.get("texto_usuario", ""),
                canal_entrada=data.get("canal_entrada", "texto"),
                confirmado_por_usuario=data.get("confirmado_por_usuario", True),
                wer_pct=data.get("wer_pct"),
                hora_simulacion=data.get("hora_simulacion"),
            )
            self._enviar_json(res)
            return

        if parsed.path == "/api/registrar_toma":
            res = AGENTE.reglas.registrar_toma(
                nombre_medicamento=data.get("medicamento", ""),
                hora_prueba=data.get("hora_simulacion"),
            )
            self._enviar_json(res)
            return

        if parsed.path == "/api/limpiar_bitacora":
            AGENTE.bitacora.limpiar_registros()
            self._enviar_json({"ok": True})
            return

        self._enviar_json({"error": "Ruta no encontrada"}, status=404)


def ejecutar_cli() -> None:
    print("=== Asistente Híbrido de Medicamentos (Modo Consola) ===")
    print("Escribe 'salir' para terminar.\n")
    while True:
        consulta = input("Paciente > ").strip()
        if not consulta or consulta.lower() == "salir":
            break
        res = AGENTE.procesar_consulta(consulta)
        dec = res["decision"]
        print(f"\n[{dec['decision']}] (Score RAG: {dec['score_rag']} | Fuentes: {dec['fuentes_citadas']})")
        print(dec["respuesta"])
        if dec["escalamiento_humano"]:
            print(f"--> ESCALAMIENTO HUMANO: {res['registro']['folio_escalamiento']} ({dec['prioridad_escalamiento']})")
        print("-" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Asistente Inteligente Híbrido de Medicamentos")
    parser.add_argument("--port", type=int, default=8000, help="Puerto del servidor web local")
    parser.add_argument("--cli", action="store_true", help="Ejecutar en modo consola interactiva")
    args = parser.parse_args()

    if args.cli:
        ejecutar_cli()
        return

    servidor = ThreadingHTTPServer(("127.0.0.1", args.port), HandlerAsistente)
    print(f"Servidor iniciado en: http://127.0.0.1:{args.port}")
    print("Presiona Ctrl+C para detener.")
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")
        servidor.server_close()


if __name__ == "__main__":
    main()
