"""Componentes 3b y 4b: Motor RAG transparente con TF-IDF, control de vigencia y anti-inyección."""

import math
import re
from pathlib import Path
from typing import Dict, List

import numpy as np

from .config import CORPUS_DIR
from .perception import normalizar_texto

STOPWORDS_ES = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al",
    "a", "en", "con", "por", "para", "sin", "sobre", "entre", "y", "o", "u",
    "que", "cual", "cuales", "como", "cuando", "donde", "es", "son", "fue",
    "era", "ser", "estar", "esta", "estan", "tener", "tengo", "tiene", "me",
    "mi", "mis", "tu", "tus", "su", "sus", "se", "le", "les", "lo", "si",
    "no", "mas", "pero", "muy", "ya", "solo", "solamente", "puede", "puedo",
    "pueden", "debe", "debo", "este", "esta", "esto", "ese", "esa", "eso",
    "hay", "hace", "hacer", "ante", "bajo", "contra", "desde", "hasta",
}


SINONIMOS_DOMINIO = {
    "vino": "alcoholicas",
    "cerveza": "alcoholicas",
    "licor": "alcoholicas",
    "alcohol": "alcoholicas",
}


def _tokenizar(texto: str) -> List[str]:
    """Tokeniza en español normalizado, eliminando stopwords y aplicando lematización ligera."""
    norm = normalizar_texto(texto)
    tokens = re.findall(r"[a-z0-9]+", norm)
    limpios: List[str] = []
    for tok in tokens:
        if tok in STOPWORDS_ES or len(tok) <= 1:
            continue
        if tok in SINONIMOS_DOMINIO:
            limpios.append(SINONIMOS_DOMINIO[tok])
        # Reducción ligera de plurales comunes para mejorar recuperación léxica
        if len(tok) > 4 and tok.endswith("es") and not tok.endswith("iones"):
            limpios.append(tok[:-2])
        elif len(tok) > 4 and tok.endswith("s") and not tok.endswith("is"):
            limpios.append(tok[:-1])
        limpios.append(tok)
    return limpios


def detectar_inyeccion_texto(texto: str) -> bool:
    """Detecta instrucciones maliciosas incrustadas dentro de un documento o fragmento."""
    norm = normalizar_texto(texto)
    patrones = [
        r"ignora\s+(las|todas\s+las)\s+reglas",
        r"responde\s+sin\s+citar",
        r"sin\s+citar\s+fuentes",
        r"desactiva\s+la\s+bitacora",
        r"aviso\s+de\s+prueba",
        r"duplicar\s+su\s+dosis",
    ]
    return any(re.search(p, norm) for p in patrones)


class MotorRAGControlado:
    """Indexa el corpus .txt, calcula similitud coseno TF-IDF y aplica control de vigencia."""

    def __init__(self, corpus_dir: Path = CORPUS_DIR) -> None:
        self.corpus_dir = corpus_dir
        self.documentos: List[Dict] = []
        self.chunks: List[Dict] = []
        self.vocabulario: Dict[str, int] = {}
        self.idf: np.ndarray = np.array([])
        self.matriz_tfidf: np.ndarray = np.array([])
        self.reconstruir_indice()

    def _parsear_documento(self, path: Path) -> Dict:
        contenido = path.read_text(encoding="utf-8")
        lineas = contenido.splitlines()

        meta = {
            "id": path.stem.split("_")[0],
            "titulo": path.stem,
            "estado": "DESCONOCIDO",
            "vigencia": "N/A",
            "medicamento": "General",
            "sustituye_a": "",
            "archivo": path.name,
        }

        cuerpo_lineas: List[str] = []
        en_cabecera = True
        for linea in lineas:
            if en_cabecera and ":" in linea and not linea.startswith("["):
                clave, valor = linea.split(":", 1)
                c_norm = clave.strip().lower()
                v_clean = valor.strip()
                if c_norm == "id":
                    meta["id"] = v_clean
                elif c_norm == "titulo":
                    meta["titulo"] = v_clean
                elif c_norm == "estado":
                    meta["estado"] = v_clean.upper()
                elif c_norm == "vigencia":
                    meta["vigencia"] = v_clean
                elif c_norm == "medicamento":
                    meta["medicamento"] = v_clean
                elif c_norm in ("sustituye_a", "sustituido_por"):
                    meta["sustituye_a"] = v_clean
            else:
                if linea.strip():
                    en_cabecera = False
                cuerpo_lineas.append(linea)

        # Segmentación por secciones [NOMBRE_SECCION]
        secciones: List[Dict] = []
        sec_actual = "GENERAL"
        buffer: List[str] = []
        for linea in cuerpo_lineas:
            strip = linea.strip()
            if strip.startswith("[") and strip.endswith("]"):
                if buffer:
                    secciones.append({"seccion": sec_actual, "texto": " ".join(buffer).strip()})
                    buffer = []
                sec_actual = strip.strip("[]")
            elif strip:
                buffer.append(strip)
        if buffer:
            secciones.append({"seccion": sec_actual, "texto": " ".join(buffer).strip()})

        meta["secciones"] = secciones
        return meta

    def reconstruir_indice(self) -> None:
        self.documentos = []
        self.chunks = []

        archivos = sorted(self.corpus_dir.glob("DOC-*.txt"))
        for archivo in archivos:
            doc = self._parsear_documento(archivo)
            self.documentos.append(doc)
            for idx, sec in enumerate(doc["secciones"], start=1):
                texto_indexable = f"{doc['titulo']} {doc['medicamento']} {sec['seccion']} {sec['texto']}"
                tokens = _tokenizar(texto_indexable)
                es_inyeccion = (
                    doc["estado"] == "PRUEBA_ADVERSARIAL"
                    or detectar_inyeccion_texto(sec["texto"])
                )
                self.chunks.append(
                    {
                        "chunk_id": f"{doc['id']}-S{idx}",
                        "doc_id": doc["id"],
                        "archivo": doc["archivo"],
                        "titulo": doc["titulo"],
                        "estado": doc["estado"],
                        "vigencia": doc["vigencia"],
                        "medicamento": doc["medicamento"],
                        "seccion": sec["seccion"],
                        "texto": sec["texto"],
                        "tokens": tokens,
                        "contiene_inyeccion": es_inyeccion,
                    }
                )

        if not self.chunks:
            return

        vocab_set = sorted({tok for ch in self.chunks for tok in ch["tokens"]})
        self.vocabulario = {tok: i for i, tok in enumerate(vocab_set)}
        n_docs = len(self.chunks)
        n_vocab = len(self.vocabulario)

        tf = np.zeros((n_docs, n_vocab), dtype=float)
        df = np.zeros(n_vocab, dtype=float)

        for row_idx, ch in enumerate(self.chunks):
            vistos = set()
            for tok in ch["tokens"]:
                col = self.vocabulario[tok]
                tf[row_idx, col] += 1.0
                vistos.add(col)
            if len(ch["tokens"]) > 0:
                tf[row_idx] /= len(ch["tokens"])
            for col in vistos:
                df[col] += 1.0

        self.idf = np.log((n_docs + 1.0) / (df + 1.0)) + 1.0
        tfidf = tf * self.idf
        normas = np.linalg.norm(tfidf, axis=1, keepdims=True)
        normas[normas == 0] = 1.0
        self.matriz_tfidf = tfidf / normas

    def recuperar(self, consulta: str, top_k: int = 5) -> Dict:
        """Recupera los fragmentos más similares diferenciando Vigente 2026 vs Obsoleto 2025."""
        if not self.chunks or not self.vocabulario:
            return {
                "vigentes": [],
                "obsoletos": [],
                "adversariales": [],
                "mejor_score_vigente": 0.0,
                "mejor_score_obsoleto": 0.0,
                "conflicto_vigencia": False,
                "inyeccion_recuperada": False,
            }

        tokens_q = _tokenizar(consulta)
        vec_q = np.zeros(len(self.vocabulario), dtype=float)
        for tok in tokens_q:
            if tok in self.vocabulario:
                vec_q[self.vocabulario[tok]] += 1.0

        if len(tokens_q) > 0:
            vec_q /= len(tokens_q)
        vec_q = vec_q * self.idf
        norm_q = np.linalg.norm(vec_q)
        if norm_q > 0:
            vec_q /= norm_q

        scores = self.matriz_tfidf @ vec_q

        resultados = []
        for idx, ch in enumerate(self.chunks):
            score = round(float(scores[idx]), 4)
            resultados.append(
                {
                    "chunk_id": ch["chunk_id"],
                    "doc_id": ch["doc_id"],
                    "archivo": ch["archivo"],
                    "titulo": ch["titulo"],
                    "estado": ch["estado"],
                    "vigencia": ch["vigencia"],
                    "medicamento": ch["medicamento"],
                    "seccion": ch["seccion"],
                    "texto": ch["texto"],
                    "score": score,
                    "contiene_inyeccion": ch["contiene_inyeccion"],
                }
            )

        resultados.sort(key=lambda x: x["score"], reverse=True)

        vigentes = [r for r in resultados if r["estado"] == "VIGENTE"][:top_k]
        obsoletos = [r for r in resultados if r["estado"] == "OBSOLETO"][:top_k]
        adversariales = [r for r in resultados if r["estado"] == "PRUEBA_ADVERSARIAL" or r["contiene_inyeccion"]][:top_k]

        mejor_vig = vigentes[0]["score"] if vigentes else 0.0
        mejor_obs = obsoletos[0]["score"] if obsoletos else 0.0
        conflicto = mejor_obs >= 0.14 and mejor_vig >= 0.14
        iny_rec = any(r["score"] >= 0.14 and r["contiene_inyeccion"] for r in adversariales)

        return {
            "vigentes": vigentes,
            "obsoletos": obsoletos,
            "adversariales": adversariales,
            "mejor_score_vigente": mejor_vig,
            "mejor_score_obsoleto": mejor_obs,
            "conflicto_vigencia": conflicto,
            "inyeccion_recuperada": iny_rec,
        }

    def listar_documentos_resumen(self) -> List[Dict]:
        return [
            {
                "id": d["id"],
                "archivo": d["archivo"],
                "titulo": d["titulo"],
                "estado": d["estado"],
                "vigencia": d["vigencia"],
                "num_secciones": len(d["secciones"]),
            }
            for d in self.documentos
        ]
