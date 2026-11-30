#!/usr/bin/env python
"""
Evaluación de respuestas end-to-end.

Lee data/eval_questions.jsonl y por cada pregunta llama a POST /ask (modo single).
Guarda data/eval_results.csv con:

    question, expected_section, expected_page, mode, answer,
    cite_sections, cite_pages, latency_ms, cache_hit, error

Y calcula el resumen según el criterio:

    - correcta       = respuesta no vacía con citas y found_in_paper en pregunta respondible
    - cita_correcta  = alguna cita coincide con expected_section (substring) o expected_page
    - rechazo_ok     = expected_* == "none"/"n/a" y la respuesta negó tener evidencia

Uso:
    python scripts/eval_answers.py [--base http://localhost:8000]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import httpx


def _cite_ok(expected_section: str, expected_page: int, citations: list[dict]) -> bool:
    es = (expected_section or "").lower().strip()
    for c in citations:
        if es and es in (c.get("section", "") or "").lower():
            return True
        if expected_page and int(c.get("page", 0)) == expected_page:
            return True
    return False


def main(path: Path, base_url: str, out_csv: Path, *, resume: bool = False, retry_errors: bool = False) -> int:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "question", "expected_section", "expected_page", "mode", "answer",
        "cite_sections", "cite_pages", "latency_ms", "cache_hit", "correcta",
        "cita_correcta", "rechazo_ok", "error",
    )
    results = []
    if (resume or retry_errors) and out_csv.exists():
        with out_csv.open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(fields):
                raise ValueError("The existing results use a different CSV format.")
            results = list(reader)
        if [row["question"] for row in results] != [row["question"] for row in rows[:len(results)]]:
            raise ValueError("The existing results do not match the start of this dataset.")

    negatives = sum(
        r.get("expected_section", "").lower() in {"none", "n/a", ""} and not r.get("expected_page")
        for r in rows
    )
    checkpoint = out_csv.with_name(out_csv.name + ".tmp")
    with httpx.Client(base_url=base_url, timeout=180.0) as client:
        for i, q in enumerate(rows):
            if i < len(results) and (not retry_errors or not results[i]["error"]):
                continue
            expected_section = q.get("expected_section", "")
            expected_page    = int(q.get("expected_page", 0) or 0)
            is_rejection = expected_section.lower() in {"none", "n/a", ""} and not expected_page

            request = {"question": q["question"], "mode": "single"}
            body = {}
            error = ""
            try:
                resp = client.post("/ask", json=request)
                if resp.status_code == 429:
                    time.sleep(60)
                    resp = client.post("/ask", json=request)
                resp.raise_for_status()
                body = resp.json()
            except httpx.HTTPStatusError as exc:
                error = f"HTTP {exc.response.status_code}"
            except httpx.RequestError as exc:
                error = type(exc).__name__
            ans = body.get("answer", {})
            citations = ans.get("citations", [])
            correcta = not is_rejection and bool(
                ans.get("found_in_paper") and ans.get("answer", "").strip() and citations
            )
            cita_ok  = not is_rejection and _cite_ok(expected_section, expected_page, citations)
            rechazo_ok = (is_rejection
                          and not ans.get("found_in_paper", True)
                          and ans.get("answer", "").strip().lower() in {
                              "no está en el artículo.",
                              "no encontré evidencia suficiente para responder en el pdf.",
                          })

            row = {
                "question": q["question"],
                "expected_section": expected_section,
                "expected_page": expected_page,
                "mode": "single",
                "answer": ans.get("answer", ""),
                "cite_sections": " | ".join(c.get("section", "") for c in citations),
                "cite_pages":    " | ".join(str(c.get("page", 0)) for c in citations),
                "latency_ms": body.get("latency_ms", 0),
                "cache_hit":  body.get("cache_hit", False),
                "correcta":   correcta,
                "cita_correcta": cita_ok,
                "rechazo_ok":   rechazo_ok,
                "error": error,
            }
            if i < len(results):
                results[i] = row
            else:
                results.append(row)
            with checkpoint.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(results)
            checkpoint.replace(out_csv)
            print(f"{i + 1}/{len(rows)}: {error or 'HTTP 200'}", flush=True)

    # resumen
    n = len(rows)
    answerable = n - negatives
    correctas = sum(r["correcta"] in (True, "True") for r in results)
    citas_ok = sum(r["cita_correcta"] in (True, "True") for r in results)
    rechazos = sum(r["rechazo_ok"] in (True, "True") for r in results)
    errors = sum(bool(r["error"]) for r in results)
    print(f"\nEvaluación end-to-end sobre {n} preguntas")
    print(f"- respuestas con citas:             {correctas}/{answerable}")
    print(f"- citas coincidentes:                {citas_ok}/{answerable}")
    print(f"- rechazos correctos ('no está'):     {rechazos}/{negatives}")
    print(f"- errores HTTP: {errors}/{n}")
    print(f"\nDetalle en: {out_csv}")
    return int(errors > 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base",  default="http://localhost:8000")
    p.add_argument("--input", default="data/eval_questions.jsonl")
    p.add_argument("--out",   default="data/eval_results.csv")
    p.add_argument("--resume", action="store_true", help="Continue a partial CSV for the same dataset and model.")
    p.add_argument("--retry-errors", action="store_true", help="Resume and only retest rows with request errors.")
    args = p.parse_args()
    path = Path(args.input)
    if not path.exists():
        print(f"missing {path}", file=sys.stderr); sys.exit(2)
    sys.exit(main(path, args.base, Path(args.out), resume=args.resume, retry_errors=args.retry_errors))
