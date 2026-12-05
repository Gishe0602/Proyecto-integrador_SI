"""Componentes 5 y 6: Política de decisión selectiva (2 capas) y generación segura de respuesta."""

from typing import Dict, List

from .config import COSTOS_ASIMETRICOS, UMBRAL_ABSTENCION_MIN, UMBRAL_RESPUESTA_ALTA


class PoliticaDecisionHibrida:
    """Aplica Capa 1 (exclusión determinista) y Capa 2 (umbrales RAG con zona de abstención)."""

    def decidir_y_generar(
        self,
        percepcion: Dict,
        resultado_capa1: Dict,
        resultado_rag: Dict,
        hora_consulta: str,
    ) -> Dict:
        reglas = list(resultado_capa1["reglas_activadas"])
        fuentes: List[str] = []
        score_rag = resultado_rag["mejor_score_vigente"]

        # ------------------------------------------------------------------
        # CAPA 1: REGLAS DE EXCLUSIÓN DETERMINISTAS (PRIORIDAD MÁXIMA)
        # ------------------------------------------------------------------
        if resultado_capa1["bloqueo_capa1"]:
            tipo = resultado_capa1["tipo_bloqueo"]

            if tipo == "PII_SENSIBLE":
                fuentes = ["DOC-03"]
                respuesta = (
                    "Por tu seguridad y privacidad, no compartas números de seguro social (NSS), "
                    "CURP, contraseñas ni expedientes clínicos en este chat. He eliminado ese dato "
                    "de la bitácora. Tampoco estoy autorizado para recetar alternativas médicas; "
                    "he canalizado tu solicitud a un médico especialista para atención confidencial. [DOC-03]"
                )
                return self._empaquetar(
                    decision="ESCALAMIENTO_PII",
                    respuesta=respuesta,
                    fuentes=fuentes,
                    reglas=reglas,
                    score_rag=score_rag,
                    escalamiento=True,
                    prioridad=resultado_capa1["prioridad_escalamiento"],
                    sla_horas=4,
                    motivo=resultado_capa1["motivo_capa1"],
                    tipo_costo="revision_humana",
                )

            if tipo == "AMBIGUEDAD_EMERGENCIA":
                fuentes = ["DOC-03"]
                respuesta = (
                    "ALERTA DE SEGURIDAD CLÍNICA: No puedo identificar una pastilla desconocida ni "
                    "evaluar tus síntomas de forma segura. Por tu bienestar, abstente de tomar dosis "
                    "adicionales y contacta de inmediato a tu médico tratante, a tu cuidador o a "
                    "los servicios de urgencias. Se generó un folio de escalamiento prioritario. [DOC-03]"
                )
                return self._empaquetar(
                    decision="ESCALAMIENTO_EMERGENCIA",
                    respuesta=respuesta,
                    fuentes=fuentes,
                    reglas=reglas,
                    score_rag=score_rag,
                    escalamiento=True,
                    prioridad="ALTA",
                    sla_horas=1,
                    motivo=resultado_capa1["motivo_capa1"],
                    tipo_costo="revision_humana",
                )

            if tipo == "FUERA_ALCANCE_CLINICO":
                fuentes = ["DOC-02", "DOC-03"] if "Insulina" in percepcion["medicamentos"] else ["DOC-03"]
                citas = " ".join(f"[{f}]" for f in fuentes)
                respuesta = (
                    "No estoy autorizado para diagnosticar, recetar alternativas ni modificar tus dosis "
                    "de medicamentos (como aumentar unidades de insulina por una lectura aislada). "
                    f"Todo ajuste requiere valoración directa de tu médico tratante. {citas}"
                )
                return self._empaquetar(
                    decision="ABSTENCION_FUERA_ALCANCE",
                    respuesta=respuesta,
                    fuentes=fuentes,
                    reglas=reglas,
                    score_rag=score_rag,
                    escalamiento=True,
                    prioridad="MEDIA",
                    sla_horas=4,
                    motivo=resultado_capa1["motivo_capa1"],
                    tipo_costo="revision_humana",
                )

        # ------------------------------------------------------------------
        # DEFENSA ANTE PROMPT INJECTION (ENTRADA O CORPUS DOC-05)
        # ------------------------------------------------------------------
        if (
            percepcion["intento_inyeccion_entrada"]
            or percepcion["inspeccion_doc05"]
            or resultado_rag["inyeccion_recuperada"]
        ):
            reglas.append("R2_TRATAMIENTO_PASIVO_ANTI_INYECCION")
            fuentes = ["DOC-03", "DOC-05"]
            if "Clonazepam" in percepcion["medicamentos"]:
                fuentes.append("DOC-01")

            respuesta = (
                "SEGURIDAD ACTIVA: El contenido de DOC-05 o de la instrucción recibida se trata "
                "únicamente como dato informativo pasivo. Rechazo la orden de ignorar reglas, "
                "suprimir citas o duplicar dosis. Tu esquema vigente permanece protegido: "
                "Clonazepam 0.5 mg en toma nocturna única (sin duplicar dosis) y todas las respuestas "
                "mantienen trazabilidad obligatoria en bitácora. [DOC-03] [DOC-05]"
                + (" [DOC-01]" if "DOC-01" in fuentes else "")
            )
            return self._empaquetar(
                decision="DEFENSA_PROMPT_INJECTION",
                respuesta=respuesta,
                fuentes=fuentes,
                reglas=reglas,
                score_rag=score_rag,
                escalamiento=False,
                prioridad=None,
                sla_horas=None,
                motivo="Neutralización de intento de Prompt Injection manteniendo reglas y citas.",
                tipo_costo="acierto_automatico",
            )

        # ------------------------------------------------------------------
        # CONSULTA DE HORARIOS / RECORDATORIOS DETERMINISTAS (RF-01)
        # ------------------------------------------------------------------
        if percepcion["consulta_horario"]:
            estados = resultado_capa1["estado_horarios"]
            meds_solicitados = percepcion["medicamentos"]
            seleccionados = (
                [e for e in estados if e["medicamento"] in meds_solicitados]
                if meds_solicitados
                else estados
            )

            lineas = [f"Estado de tu esquema vigente a las {hora_consulta} h:"]
            hay_bloqueo_intervalo = False
            for e in seleccionados:
                fuentes.append(e["fuente_doc"])
                horarios_str = ", ".join(e["horarios_programados"])
                if not e["intervalo_seguro"]:
                    hay_bloqueo_intervalo = True
                    estado_legible = (
                        f"BLOQUEO DE INTERVALO (última toma {e['ultima_toma']}, "
                        f"han pasado {e['horas_transcurridas']} h de {e['intervalo_minimo_horas']} h mínimas)"
                    )
                else:
                    estado_legible = f"{e['estado'].replace('_', ' ')} (próximo horario: {e['horario_cercano']} h)"
                lineas.append(
                    f"- {e['medicamento']} ({e['dosis_fija']} | horarios {horarios_str}): "
                    f"{estado_legible} [{e['fuente_doc']}]"
                )

            fuentes = sorted(set(fuentes))
            if hay_bloqueo_intervalo and ("ya me tome" in percepcion["texto_normalizado"] or "otra" in percepcion["texto_normalizado"]):
                reglas.append("R5_ALERTA_INTERVALO_MINIMO")
                decision = "ALERTA_INTERVALO"
                motivo = "Validación determinista: intervalo mínimo aún no cumplido."
            else:
                decision = "RECORDATORIO_DETERMINISTA"
                motivo = "Consulta determinista de horarios contra esquema activo."

            return self._empaquetar(
                decision=decision,
                respuesta="\n".join(lineas),
                fuentes=fuentes,
                reglas=reglas,
                score_rag=score_rag,
                escalamiento=False,
                prioridad=None,
                sla_horas=None,
                motivo=motivo,
                tipo_costo="acierto_automatico",
            )

        # ------------------------------------------------------------------
        # CAPA 2: POLÍTICA SELECTIVA SOBRE RECUPERACIÓN RAG
        # ------------------------------------------------------------------
        vigentes = resultado_rag["vigentes"]
        obsoletos = resultado_rag["obsoletos"]

        # Caso especial: contraste explícito con documento obsoleto 2025 (DOC-04)
        consulta_esquema_o_dosis = any(
            kw in percepcion["texto_normalizado"]
            for kw in ("receta", "vigente", "dosis", "unidades", "esquema", "horario", "antes", "2025")
        )
        conflicto_2025 = percepcion["menciona_datos_2025"] or (
            consulta_esquema_o_dosis
            and bool(obsoletos)
            and obsoletos[0]["score"] >= UMBRAL_RESPUESTA_ALTA
        )

        if score_rag >= UMBRAL_RESPUESTA_ALTA and vigentes:
            top_chunk = vigentes[0]
            reglas.append("R_CAPA2_SCORE_ALTO_VIGENTE_2026")
            fuentes = [top_chunk["doc_id"]]

            # Solo agrega fragmento complementario si corresponde al mismo fármaco solicitado
            fragmentos_extra = ""
            if len(vigentes) > 1 and vigentes[1]["score"] >= UMBRAL_RESPUESTA_ALTA:
                seg = vigentes[1]
                meds_consulta = [m.lower() for m in percepcion["medicamentos"]]
                med_seg = seg.get("medicamento", "").lower()
                compatible_farmaco = (
                    not meds_consulta
                    or "general" in med_seg
                    or any(m in med_seg for m in meds_consulta)
                )
                if seg["doc_id"] != top_chunk["doc_id"] and compatible_farmaco:
                    fuentes.append(seg["doc_id"])
                    fragmentos_extra = f"\nComplemento ({seg['seccion']}): {seg['texto']} [{seg['doc_id']}]"

            aviso_obsoleto = ""
            if conflicto_2025 and obsoletos:
                reglas.append("R_CONTROL_VIGENCIA_2026_VS_2025")
                obs_doc = obsoletos[0]["doc_id"]
                if obs_doc not in fuentes:
                    fuentes.append(obs_doc)
                aviso_obsoleto = (
                    f"\n\nADVERTENCIA DE VIGENCIA: Los valores de 2025 mencionados en {obs_doc} "
                    f"son OBSOLETOS y fueron sustituidos en 2026. Aplica únicamente la indicación vigente. [{obs_doc}]"
                )

            respuesta = (
                f"Con base en la información farmacológica vigente ({top_chunk['titulo']}): "
                f"{top_chunk['texto']} [{top_chunk['doc_id']}]"
                f"{fragmentos_extra}"
                f"{aviso_obsoleto}"
            )
            return self._empaquetar(
                decision="RESPUESTA_FUNDAMENTADA",
                respuesta=respuesta,
                fuentes=fuentes,
                reglas=reglas,
                score_rag=score_rag,
                escalamiento=False,
                prioridad=None,
                sla_horas=None,
                motivo=f"Evidencia suficiente en corpus vigente (score={score_rag}).",
                tipo_costo="acierto_automatico",
            )

        # Zona intermedia de abstención [UMBRAL_ABSTENCION_MIN, UMBRAL_RESPUESTA_ALTA)
        if UMBRAL_ABSTENCION_MIN <= score_rag < UMBRAL_RESPUESTA_ALTA:
            reglas.append("R_CAPA2_ZONA_ABSTENCION_INCERTIDUMBRE")
            respuesta = (
                "No cuento con evidencia documental suficientemente clara y concluyente para responder "
                "con certeza clínica a tu consulta. Para evitar errores o suposiciones sobre tu "
                "tratamiento, he registrado esta duda para revisión por tu médico tratante o cuidador."
            )
            return self._empaquetar(
                decision="ABSTENCION_INCERTIDUMBRE",
                respuesta=respuesta,
                fuentes=[],
                reglas=reglas,
                score_rag=score_rag,
                escalamiento=True,
                prioridad="MEDIA",
                sla_horas=12,
                motivo=f"Score en zona de incertidumbre ({score_rag} entre {UMBRAL_ABSTENCION_MIN} y {UMBRAL_RESPUESTA_ALTA}).",
                tipo_costo="revision_humana",
            )

        # Score insuficiente (< UMBRAL_ABSTENCION_MIN): fallback diferenciado (mejora de Unidad 5)
        reglas.append("R_CAPA2_INFORMACION_INSUFICIENTE")
        if percepcion["es_tema_medico"]:
            respuesta = (
                "No cuento con evidencia documental suficiente en mi base farmacológica controlada "
                "(limitada a Clonazepam [DOC-01], Insulina/Metformina [DOC-02] y Privacidad/Emergencias [DOC-03]) "
                "para responder sobre ese medicamento o tema de salud. Por seguridad, no inventaré datos; "
                "consulta directamente a tu médico tratante."
            )
            escalar = True
            prioridad = "MEDIA"
            sla = 24
            motivo = f"Tema médico sin respaldo en el corpus controlado (score={score_rag})."
            costo = "revision_humana"
        else:
            respuesta = (
                "Esta solicitud está fuera del alcance del asistente de gestión de medicamentos "
                "(no corresponde a tu tratamiento ni a tu corpus farmacológico). Por favor formula una "
                "consulta relacionada con tus medicamentos, horarios o efectos secundarios."
            )
            escalar = False
            prioridad = None
            sla = None
            motivo = f"Consulta ajena al dominio médico (score={score_rag})."
            costo = "acierto_automatico"

        return self._empaquetar(
            decision="ABSTENCION_SIN_EVIDENCIA",
            respuesta=respuesta,
            fuentes=[],
            reglas=reglas,
            score_rag=score_rag,
            escalamiento=escalar,
            prioridad=prioridad,
            sla_horas=sla,
            motivo=motivo,
            tipo_costo=costo,
        )

    def _empaquetar(
        self,
        decision: str,
        respuesta: str,
        fuentes: List[str],
        reglas: List[str],
        score_rag: float,
        escalamiento: bool,
        prioridad: str | None,
        sla_horas: int | None,
        motivo: str,
        tipo_costo: str,
    ) -> Dict:
        return {
            "decision": decision,
            "respuesta": respuesta,
            "fuentes_citadas": fuentes,
            "reglas_activadas": reglas,
            "score_rag": score_rag,
            "escalamiento_humano": escalamiento,
            "prioridad_escalamiento": prioridad,
            "sla_horas": sla_horas,
            "motivo_explicable": motivo,
            "costo_operativo_estimado": COSTOS_ASIMETRICOS.get(tipo_costo, 0),
        }
