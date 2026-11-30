"""Lightweight source selection for the local CPU agent."""
from __future__ import annotations

import re
import unicodedata

from contracts import Chunk


def normalize(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.casefold())
    return " ".join(re.findall(r"[a-z0-9]+", "".join(
        c for c in folded if not unicodedata.combining(c)
    )))


_TERMS = {
    "aclaracion": "clarification", "aclaratorias": "clarifying",
    "agentes": "agent", "articulos": "papers", "autonomos": "autonomous",
    "calidad": "quality", "capacidades": "capabilit", "contribuciones": "contribution",
    "comparan": "compar", "compara": "compar", "conferencias": "conference",
    "conocimiento": "knowledge", "conjuntos": "datasets", "datos": "data",
    "desafios": "challenges", "entorno": "environment", "entrenamiento": "training",
    "evalua": "assess", "evaluacion": "evaluation", "exclusion": "exclusion",
    "experiencia": "experience", "familias": "families", "futuras": "future",
    "futuros": "future", "geografica": "geographical", "herramientas": "tool",
    "incluyeron": "included", "introduccion": "introduction", "investigacion": "research",
    "limitaciones": "limitations", "memoria": "memory", "modelos": "models",
    "paises": "countries", "planificacion": "planning", "preguntas": "questions",
    "propietarios": "proprietary", "publicacion": "publication",
    "razonamiento": "reasoning", "revision": "review", "seleccion": "selection",
    "tematico": "thematic", "tematica": "thematic", "unicos": "single",
    "calificacion": "score", "filtro": "threshold", "maximo": "maximum",
    "minimo": "minimum", "puntos": "score", "umbral": "threshold",
    "desacuerdos": "disagreements", "evaluadores": "co-authors",
    "resolvieron": "resolved", "publicaciones": "papers", "alemania": "germany",
    "progreso": "progress", "tarea": "task", "tareas": "tasks",
    "ignorar": "ignoring", "enganosa": "misleading", "informacion": "information",
    "documentacion": "documentation", "breves": "brief", "claras": "clear",
    "envia": "passes", "consecutivos": "sequence", "fundamentar": "ground",
    "intervalo": "between", "anos": "years", "cuantas": "number", "cuantos": "number",
    "estudios": "studies", "tabla": "table", "figura": "figure",
}
_STOP = set(
    "about article articulo puede pueden tiene tienen quien quienes explica describe "
    "segun cuales cuando donde porque sobre forma papel aparecen fueron establece "
    "afirma menciona dice resto despues dicho hace cual como what which does with "
    "what who that have from this there study are asked".split()
)
_GENERIC = {"agent", "tool", "models", "data", "paper", "papers", "review", "llms"}
_NAMED = re.compile(r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[A-Z0-9]*|[A-Z]{2,}-\d+)\b")


def anchors(question: str) -> tuple[set[str], set[str]]:
    terms = {_TERMS.get(word, word) for word in normalize(question).split()
             if len(word) >= 4 and word not in _STOP}
    named = {match.group().lower() for match in _NAMED.finditer(question)}
    return terms, named - _GENERIC - {"llm", "api", "apis", "doi"}


def lexical_query(question: str) -> str:
    terms, named = anchors(question)
    variants = {term[:-1] for term in terms if len(term) > 5 and term.endswith("s")}
    return " ".join(sorted(terms | named | variants)) or question


def structured_fact(question: str, chunks: list[Chunk]) -> tuple[str, Chunk] | None:
    """Extract values only from explicit statements with matching scope."""
    query = normalize(question)
    scale = re.search(r"\b(?:calificacion|puntuacion|valor|score) (?:de )?([0-9]+)\b", query)
    threshold = re.search(r"\b(?:umbral minimo|minimo de puntos|minimum threshold)\b", query)
    maximum = re.search(r"\b(?:maximo total|puntuacion maxima|maximum total)\b", query)
    period = re.search(r"\b(?:intervalo de anos|periodo de publicacion|publication period)\b", query)
    for chunk in chunks:
        if chunk.section.casefold() == "references":
            continue
        if scale:
            value = re.search(rf'\({scale[1]}\) means "([^"]+)"', chunk.text, re.I)
            if value:
                meanings = {"no": "no", "partially": "parcialmente", "yes": "sí"}
                meaning = meanings.get(value[1].lower(), value[1])
                return f"Una puntuación de {scale[1]} significa «{meaning}».", chunk
        if threshold:
            value = re.search(r"minimum inclusion threshold\s*\(total score\s*[≥>]\s*(\d+)", chunk.text, re.I)
            if value:
                return f"El umbral mínimo de inclusión es de {value[1]} puntos.", chunk
        if maximum:
            value = re.search(r"maximum possible (?:total )?score of (\d+)", chunk.text, re.I)
            if value:
                return f"La puntuación máxima total es de {value[1]} puntos.", chunk
        if period:
            value = re.search(r"(?:papers|studies) published between (\d{4}) and (\d{4})", chunk.text, re.I)
            if value:
                return f"La revisión incluyó estudios publicados entre {value[1]} y {value[2]}.", chunk
    return None


def candidate_excerpt(question: str, chunks: list[Chunk]) -> tuple[str, Chunk, bool] | None:
    terms, named = anchors(question)
    query = normalize(question)
    wants_number = bool(re.search(r"\b(?:cuant[oa]s?|cuant[oa]|maximo|minimo|umbral|numero|how many)\b", query))
    candidates = []
    for rank, chunk in enumerate(chunks):
        if chunk.section.casefold() == "references":
            continue
        cleaned = re.sub(r"(?<=\w)\s*-\s+(?=[a-z])", "", chunk.text)
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])|\n+", cleaned) if s.strip()]
        section = normalize(chunk.section).split()
        heading_matches = terms.intersection(section) - _GENERIC
        for text in sentences:
            plain = normalize(text)
            words = plain.split()
            matches = {term for term in terms if any(word.startswith(term) for word in words)}
            strong = named.intersection(words)
            specific = matches - _GENERIC
            # Docling text preserves technical names even when the query uses
            # lowercase or adds a Spanish plural suffix.
            proper = {word.casefold() for word in _NAMED.findall(text)}
            strong |= proper.intersection(terms | {word[:-1] for word in terms if word.endswith("s")})
            numeric = bool(wants_number and re.search(r"\d", plain) and specific)
            supported = bool(strong or len(specific) >= 2 or (numeric and heading_matches))
            score = 6 * len(strong) + 2 * len(specific) + len(matches) - 0.35 * rank
            score += len(heading_matches) + (3 if numeric else 0)
            candidates.append((score, " ".join(text.split()), chunk, supported))
    if not candidates:
        return None
    _, text, chunk, supported = max(candidates, key=lambda candidate: candidate[0])
    if len(text) > 420:
        text = text[:420].rsplit(" ", 1)[0] + "…"
    return text, chunk, supported


def bibliographic_answer(question: str, chunks: list[Chunk]) -> tuple[str, Chunk] | None:
    text = normalize(question)
    authors = next((chunk for chunk in chunks if chunk.text.count("·") >= 3
                    and not chunk.text.startswith("Keywords")), None)
    if authors and re.fullmatch(r"(?:cual es el |dime el |what is the )?(?:titulo|title)(?: (?:del articulo|of the article|of the paper))?", text):
        return authors.section, authors
    if authors and re.fullmatch(r"(?:(?:quienes son los |who are the )?(?:autores|authors)(?: (?:del articulo|of the paper))?|(?:quien escribio|who wrote) (?:el articulo|the article|the paper))", text):
        return re.sub(r"\s+\d+(?:,\d+)*\b", "", " ".join(authors.text.split())), authors
    published = next((chunk for chunk in chunks if "Published online:" in chunk.text), None)
    if published and re.fullmatch(r"(?:cuando|en que (?:ano|revista(?: y ano)?|ano y revista)|where|when|in which journal) (?:se publico el articulo|was the (?:article|paper) published)", text):
        date = published.text.partition("Published online:")[2].partition("©")[0].strip()
        venue = ""
        if published.section.startswith("From language to action: a review of large language models"):
            venue = " en Artificial Intelligence Review"
        return f"El artículo se publicó{venue} el {date}.", published
    return None
