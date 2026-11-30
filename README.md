# Agente RAG sobre un survey Q1

**Integrantes:** Hervey Navarro Olazaran (código y backend) · Miguel (modelos reales, evaluación y demo).

Un agente conversacional que responde preguntas únicamente sobre un artículo
científico (survey). Recupera pasajes con búsqueda híbrida sobre OpenSearch,
los re-rankea, y un LLM razona con ellos para responder citando sección y
página. Registra cada corrida en PostgreSQL y las expone en `/admin`.

---

## 1. Resumen

El agente responde preguntas en chat o en modo "pregunta única" sobre un único
PDF. Si no hay evidencia, responde literalmente *"No está en el artículo."*.
Incluye panel `/admin` con métricas de tokens, latencia, tasa de cache hit,
errores y actividad. Todo levanta con `make smoke` usando modelos falsos; se
pasa a modelos reales cambiando `FAKE_MODELS=true` → `false` en `.env`.

---

## 2. Artículo

| Campo     | Valor                                                                                       |
| --------- | ------------------------------------------------------------------------------------------- |
| Título    | *From language to action: a review of large language models as autonomous agents and tool users* |
| Autores   | Sadia Sultana Chowa, Riasad Alvi, Subhey Sadi Rahman, Md Abdur Rahman, Mohaimenul Azam Khan Raiaan, Md Rafiqul Islam, Mukhtar Hussain, Sami Azam |
| Revista   | *Artificial Intelligence Review* (Springer)                                                 |
| Volumen   | 59, artículo 71 (2026)                                                                      |
| DOI       | [10.1007/s10462-025-11471-9](https://doi.org/10.1007/s10462-025-11471-9)                     |
| PDF local | `resources/article.pdf`                                                                     |

**Cuartil Q1:** *Artificial Intelligence Review* es Q1 en SJR para la
categoría "Artificial Intelligence" (Springer Nature).

![Evidencia Q1 — SCImago](docs/evidencia_q1.png)

**Por qué este survey.** Cubre exactamente el dominio del agente que
construimos (LLMs como agentes que usan herramientas), lo que da sentido a
preguntas semánticas que un sistema de recuperación debe resolver, y tiene
secciones claras, tablas y figuras — material útil para probar Docling.

---

## 3. Arquitectura

### Flujo de una pregunta

```mermaid
flowchart LR
  User([Usuario]) -->|chat o single| React[React/Vite]
  React -->|POST /ask| API[FastAPI]
  API -->|rate limit, cache, historial| Redis[(Redis)]
  API -->|insert runs, messages| PG[(PostgreSQL)]
  API -->|run agent| Agent[Pydantic AI Agent]
  Agent -->|tool search_paper| Retrieve[retrieve - RRF]
  Retrieve -->|BM25 + kNN| OS[(OpenSearch)]
  Retrieve -->|rerank opcional| vLLMrr[vLLM rerank]
  Agent -->|chat completions| Ollama[Ollama nativo<br/>nemotron-3-nano:4b]
  API --> React
  Admin([/admin/]) -->|X-Admin-Token| API
```

### Ingesta (una sola vez)

```mermaid
flowchart LR
  PDF[(resources/article.pdf)] --> Docling
  Docling -->|chunks + tablas markdown| CJ[data/chunks.jsonl]
  Docling -->|imágenes| Figs[data/figures/]
  Figs --> vLLMvlm[vLLM Qwen2.5-VL-7B]
  vLLMvlm -->|descripción| CJ
  CJ --> vLLMemb[vLLM Nemotron-Embed]
  vLLMemb -->|vectores 1024| Load[Bulk load OpenSearch]
  Load --> OS2[(OpenSearch BM25 + knn_vector)]
```

### Componentes del stack obligatorio

| Componente       | Rol en el proyecto                                                                                     |
| ---------------- | ------------------------------------------------------------------------------------------------------ |
| **Docling**      | Convierte el PDF a chunks jerárquicos, tablas en markdown y extrae figuras con pie y página.           |
| **Hugging Face** | Distribuye los 3 modelos (embed, rerank, VLM); `scripts/download_models.py` puebla el volumen `hfcache`. |
| **vLLM**         | Sirve `/v1/embeddings`, `/v1/score` (rerank) y `/v1/chat/completions` (VLM) compatible con OpenAI.    |
| **Ollama**       | Corre `nemotron-3-nano:4b` **nativo** en el host (GPU de Apple). Los contenedores lo llaman por `host.docker.internal:11434`. |
| **OpenSearch**   | Índice híbrido: `text` (BM25) + `knn_vector` 1024-dim HNSW cosine.                                     |
| **Redis**        | Caché de respuestas (single-mode, TTL 10 min), historial de chat (TTL 24 h), rate limit por IP (30 req/min). |
| **PostgreSQL**   | Esquema `conversations`, `messages`, `runs`; agregaciones con `percentile_cont` para `/admin`.          |
| **FastAPI**      | Endpoints `/ask`, `/healthz`, `/admin/stats`, `/admin/runs`.                                           |
| **Pydantic AI**  | Agente con herramienta `search_paper`, `output_type=Answer`, system prompt estricto.                   |
| **React**        | SPA con tres rutas: `/` (chat), `/single` (caja única), `/admin` (KPIs y corridas).                    |
| **Docker**       | Un solo compose con 4 perfiles: `default`, `models`, `ingest`, `tunnel`.                               |
| **ngrok**        | Perfil `tunnel` expone el frontend para la demo.                                                       |

---

## 4. Hardware y justificación de modelos

### Hardware

| Máquina           | RAM   | GPU                  | Rol                                             |
| ----------------- | ----- | -------------------- | ----------------------------------------------- |
| Mac de Hervey     | 8 GB  | — (Intel iGPU)       | Desarrollo con `FAKE_MODELS=true`.              |
| Mac de Miguel     | 24 GB | Apple Silicon        | Modelos reales, ingesta, evaluación y demo.     |

**Medición real en la Mac de Miguel (25-nov-2026):**

| Fuente                        | Memoria   |
| ----------------------------- | --------- |
| macOS (equipo completo)       | 20 GB     |
| Docker (5 contenedores)       | 1.08 GiB  |
| Ollama (`nemotron-3-nano:4b`) | 3.3 GB    |

> La cifra de macOS incluye el resto de procesos del sistema.
> El registro de la demo identifica Apple Silicon y 24 GB de RAM.
> La validación posterior se ejecutó en Windows con Ubuntu WSL 2 y gráficos AMD Radeon.

### Modelos

| Modelo                                   | Función                           | Servidor | Por qué                                                                                   |
| ---------------------------------------- | --------------------------------- | -------- | ----------------------------------------------------------------------------------------- |
| `nvidia/Nemotron-3-Embed-1B-BF16`        | Embeddings de consulta y pasajes  | **vLLM** | 1B cabe en Mac con 24 GB; endpoint `/v1/embeddings` OpenAI-compat; soporta recorte Matryoshka a 1024 dims. |
| `nvidia/llama-nemotron-rerank-1b-v2`     | Rerank de los top-k                | **vLLM** | Cross-encoder liviano (1B); mejora precisión del top-5 sin costo generativo.             |
| `Qwen/Qwen2.5-VL-7B-Instruct`            | Descripción de figuras            | **vLLM** | Visión + texto; solo se usa en la etapa `ingest` de la ingesta, luego se apaga.          |
| `nemotron-3-nano:4b` (Ollama)            | LLM generador (razonar y citar)   | **Ollama nativo** | 4B (~2.8 GB) corre con la GPU de Apple vía Metal; respuestas rápidas en 24 GB.    |

**Por qué este reparto entre vLLM y Ollama.** vLLM da el estándar OpenAI y
corre los 3 modelos "de infraestructura" (embed, rerank, VLM) desde dentro de
Docker. El LLM generador queremos que use la GPU de Apple; Docker en macOS
no la expone, así que Ollama corre nativo y los contenedores lo llaman por
`host.docker.internal`.

**Por qué la variante 4b y no 30b.** 30B pesa ~17 GB, deja sin aire al resto
del stack (OpenSearch 512 MB de heap + vLLM embed 2.3 GB + rerank 2.5 GB +
Docker/macOS). La 4b razona lo suficiente para RAG con contexto citado y
deja margen para la ingesta.

**Por qué Qwen-VL solo durante la ingesta.** 15 GB en memoria; se levanta en
el perfil `ingest`, se corre `python -m retrieval.ingest figures`, y se apaga.
No queda residente durante la demo.

> ⚠️ **Sustitución en la demo del 25-nov.** vLLM no levantó en macOS/Apple
> Silicon y los 3 modelos marcados arriba se sirvieron desde llama.cpp
> (embeddings) y Ollama (VLM); el reranker quedó desactivado. El código,
> el compose y los flags de vLLM siguen presentes y verificables.
> Justificación completa en [§15 — Sustitución de vLLM](#15-limitaciones-y-trabajo-futuro).

---

## 5. Ingesta con Docling

Pipeline en 4 etapas (`retrieval/ingest.py`):

```
chunks     PDF -> HierarchicalChunker + tablas markdown + extracción de figuras
figures    describe cada figura con Qwen-VL (chat completions con imagen base64)
embeddings prefija "query: "/"passage: ", trunca a 1024 dims, re-normaliza L2
load       crea índice OpenSearch y bulk-load
```

Cada chunk se guarda con estos metadatos (`contracts.Chunk`):

```json
{
  "id": "uuid",
  "text": "…",
  "section": "4.2 Open-source agents",
  "page": 23,
  "kind": "text | table | figure",
  "score": 0.0
}
```

Jerarquía de sección: Docling expone `meta.headings` con los encabezados
anidados; los juntamos con `" / "` para conservar la ruta. La página viene
del primer `prov.page_no` del chunk. Tablas: `TableItem.export_to_markdown()`.
Figuras: imagen extraída a `data/figures/figure_###.png` y descripción
posterior con el VLM.

### Ejemplo de chunks reales

Extraídos de `data/chunks.jsonl` después de correr `make smoke` con el PDF
real (446 chunks totales):

```json
{"kind":"text","section":"References","page":55,
 "text":"Ritore A, Oprescu AM, Estirado Bronchalo A, Armengol de la Hoz MA (2024) Covid data for shared learning (cdsl): a comprehensive, multimodal covid-19 dataset from hm hospitales (version 1.0.0). PhysioNet…"}

{"kind":"text","section":"4.2 Open-source agents","page":23,
 "text":"These systems rely on prompting pipelines and lightweight planners, demonstrating that open models can match closed systems in restricted domains…"}

{"kind":"table","section":"Table","page":41,
 "text":"| Dataset | Dataset type | Limitations | … |\n|---|---|---|---|\n| … | … | … | … |"}
```

**Figura 4, página 19.** Docling exportó el diagrama de LOMAR. La figura
muestra cinco ramas que parten del encabezado LOMAR y se dirigen a LLM,
Objective, Memory, Action y Rethink. Se verificaron esos rótulos en el
recorte y se incluyeron como contexto para
[`SmolVLM-256M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct)
en la corrida de CPU. El modelo devolvió los cinco rótulos.

![Figura 4 de LOMAR extraída con Docling](docs/figure4_cpu.png)

El [fragmento y la instrucción enviados al VLM](docs/figure4_cpu.json) se
pueden reproducir con `scripts/describe_cpu_figure.py` en el contenedor API.

---

## 6. Recuperación (OpenSearch)

Configuración del índice (`retrieval/retrieval/index.py`):

```python
"vector": {
    "type": "knn_vector",
    "dimension": 1024,
    "method": {
        "name": "hnsw",
        "space_type": "cosinesimil",
        "engine": "lucene",
    },
}
```

- **Dimensión 1024**: recortada de los 2048 nativos del modelo y
  re-normalizada L2, como permite la model card (Matryoshka).
- **HNSW + cosine** en el engine `lucene` (sin plugin extra, suficiente para
  un corpus de ~500 chunks).
- **Chunk size**: Docling decide por jerarquía; el `HierarchicalChunker`
  devuelve chunks de ~200–500 tokens que respetan los encabezados.

### `retrieve(query, k=5)`

1. BM25 sobre `text` → top-20 candidatos.
2. kNN con el vector de la consulta (prefijo `query: `) → top-20 candidatos.
3. **RRF** en Python (k=60) fusiona ambas listas.
4. Si `USE_RERANKER=true`, el reranker vLLM (`/v1/score`) re-ordena los
   top-20 y devolvemos top-k.
5. El resultado se cachea en Redis 1 h bajo la llave
   `retrieve:<modelo>:<reranker>:<k>:<query>`.

### Por qué top-k=5 y RRF

- **k=5**: el LLM 4b necesita contexto justo; más chunks diluyen la
  atención y suben latencia.
- **RRF** no requiere calibrar escalas entre BM25 y coseno — solo rangos —
  lo que lo hace robusto a cambios de modelo de embeddings.

### Evidencia Hit@5 / MRR@5

Script: `scripts/eval_retrieval.py` (compara BM25 vs vectores vs híbrida vs
híbrida + rerank sobre `data/eval_questions.jsonl`).

**Medición de hoy, 18 preguntas de `data/eval_questions.jsonl`, `FAKE_MODELS=true`:**

| Configuración       | Hit@5   | MRR@5  |
| ------------------- | ------- | ------ |
| BM25                | 22.22 % | 0.120  |
| Vectores (kNN)      |  5.56 % | 0.014  |
| Híbrida (RRF)       | 11.11 % | 0.074  |
| Híbrida + rerank    | 11.11 % | 0.074  |

> Solo la fila **BM25** es significativa aquí: los vectores son `sha256(text)`
> determinísticos y el reranker falso mantiene el orden de entrada, por lo
> que vectores / híbrida / rerank miden la plomería, no calidad semántica.

**Medición real en la Mac de Miguel (25-nov-2026, 28 preguntas, embeddings
Nemotron 1024-dim servidos por llama.cpp, búsqueda híbrida, reranker
*desactivado* porque no se validó vLLM):**

| Configuración                       | Hit@5           |
| ----------------------------------- | --------------- |
| Híbrida (BM25 + kNN real)           | **24 / 28 = 85.71 %** |

**Medición con modelos reales en CPU (Windows/WSL, 29-nov-2026).**
Se usaron 28 preguntas, los 513 fragmentos de Docling y un índice separado en
OpenSearch. Los embeddings de 384 dimensiones fueron de
[`multilingual-e5-small`](https://huggingface.co/intfloat/multilingual-e5-small).
El reranking usó
[`mmarco-mMiniLMv2-L12-H384-v1`](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1).

| Configuración | Hit@5 | MRR@5 |
| ------------- | ----: | ----: |
| BM25 | 42.86 % | 0.239 |
| Vectores | 67.86 % | 0.493 |
| Híbrida (RRF) | 75.00 % | 0.583 |
| Híbrida (RRF) + rerank | 75.00 % | 0.644 |

El reranking conservó los 21 aciertos en las primeras cinco posiciones y
mejoró el rango recíproco medio de 0.583 a 0.644. Esta medición corresponde
a los modelos de CPU. Se reproduce con `bash scripts/eval_cpu_retrieval.sh`.

---

## 7. Agente (Pydantic AI)

Archivo: `backend/backend/agent.py`.

**Herramienta expuesta:**

```python
@agent.tool
def search_paper(ctx, query: str, k: int = 5) -> list[dict]:
    # Llama a retrieve() y devuelve id, text, section, page, kind, score.
```

**Salida tipada:** `output_type=Answer` donde
`Answer = {answer: str, citations: list[Citation], found_in_paper: bool}`.
El LLM no puede responder texto plano — Pydantic AI lo fuerza a emitir esa
estructura, por lo que las citas van siempre tipadas.

**System prompt (literal, en `agent.py:41`):**

> Eres un asistente que responde preguntas sobre un artículo científico
> concreto. Reglas estrictas:
> 1. SIEMPRE llama primero a la herramienta `search_paper` con la pregunta.
> 2. Responde ÚNICAMENTE con información presente en los chunks devueltos.
> 3. Cita cada afirmación con la sección y el número de página del chunk.
> 4. Si los chunks no contienen evidencia para la pregunta, responde
>    exactamente: *"No está en el artículo."* y deja `found_in_paper=false`.
> 5. Responde en el mismo idioma en el que está escrita la pregunta.
> 6. No inventes referencias, autores ni números.

**Manejo de errores:**

| Escenario                              | Comportamiento                                                                             |
| -------------------------------------- | ------------------------------------------------------------------------------------------ |
| El LLM está caído (Ollama / vLLM)      | `/ask` captura la excepción, inserta una fila en `runs` con `error=...`, devuelve HTTP 500 con el detalle. La UI muestra el mensaje. |
| `retrieve()` no devuelve chunks         | El agente emite *"No está en el artículo."* con `found_in_paper=false` y 0 citas.          |
| Timeout del cliente HTTP (60 s)        | `httpx.Timeout` burbujea como 500 + run con error.                                         |
| Pregunta en otro idioma                 | Punto 5 del system prompt: responde en el idioma de la pregunta.                           |

**Modo falso:** cuando `FAKE_MODELS=true`, el LLM real se sustituye por un
`FunctionModel` (Pydantic AI) que fuerza la llamada a `search_paper` y
compone la respuesta usando chunks reales devueltos por OpenSearch. Esto
permite probar toda la plomería (citas, registro en `runs`, caché) sin
descargar modelos.

---

## 8. Evaluación

Criterio de calificación **por pregunta** (en `scripts/eval_answers.py`):

- **Correcta**: `found_in_paper=true` y la respuesta no está vacía.
- **Cita correcta**: alguna cita devuelta coincide por substring de sección o
  por número de página con el campo `expected_*`.
- **Rechazo correcto**: para preguntas marcadas con `expected_section`
  vacío o `"none"`, el agente debe devolver *"No está en el artículo."* con
  `found_in_paper=false`.

Formato del dataset `data/eval_questions.jsonl` (1 JSON por línea):

```json
{"question": "¿Qué define a un agente LLM?", "expected_section": "Introduction", "expected_page": 2}
```

El dataset debe incluir como mínimo:

- 10 preguntas de texto (secciones distintas),
- 3 preguntas sobre figuras,
- 3 preguntas sobre tablas,
- 3 preguntas que el artículo **no** responde (para rechazo).

Ejemplo semilla en `data/eval_questions.example.jsonl` (3 preguntas reales
del artículo).

El dataset versionado en `data/eval_questions.jsonl` contiene **28 preguntas**:
13 de texto, 6 de tablas, 6 de figuras y 3 de rechazo. Las 10 preguntas
añadidas para esta entrega se verificaron contra el PDF. Los resultados
históricos siguientes corresponden a los conjuntos usados durante la demo.

### Resultado real en la Mac de Miguel (25-nov-2026, 28 preguntas)

- Índice con **446 fragmentos** (texto + tablas) y las **7 figuras numeradas**
  descritas con **Qwen2.5-VL 7B en Ollama**.
- Configuración: embeddings Nemotron 1024-dim (llama.cpp), búsqueda híbrida
  en OpenSearch, reranker *desactivado*, **Nemotron-3 Nano 4B** en Ollama con
  ventana de **16 384 tokens**.
- **Hit@5 = 24 / 28 = 85.71 %**.
- Demo sobre LOMAR: respuesta en **78 s**, citas de la **sección 6.1.1** y de
  la **figura 4**, ambas en **página 19**.
- El chat respondió *"No está en el artículo."* a una pregunta sin evidencia.
- Panel `/admin` exigió el token.
- La configuración original de **vLLM embed + reranker** requiere una
  validación en un equipo con CUDA. La comparación en CPU está en la sección 6.

### Resultado histórico con `FAKE_MODELS=true`

(18 preguntas, pipeline-check):

- `correctas (answer con fundamento)` = **18/18 = 100 %**
- `citas correctas`                   = **2/18 = 11.11 %**
- `rechazos correctos ('no está')`    = **0/18**

Interpretación honesta: el `FunctionModel` falso siempre arma una respuesta
a partir del primer chunk que devuelve retrieval y nunca rechaza, por eso
"correctas" sale 100 % y "rechazos" sale 0. **La métrica útil hoy es la
columna de citas correctas**, que confirma que el pipeline cita las secciones
reales devueltas por OpenSearch. Con modelos reales, las 3 preguntas de
rechazo deberían pasar.

La demo con Ollama dejó el Hit@5 y un ejemplo de respuesta con citas.
En Windows se realizó además una evaluación real por fases en el Ryzen 3
4300U. vLLM 0.19.1 sirvió E5 en CPU y produjo embeddings de 384 componentes.
El vector de un pasaje largo coincidió con su vector indexado previamente
con Transformers (similitud coseno > 0.99999). OpenSearch recuperó los
resultados de las 28 preguntas antes de apagar vLLM.

- [Recuperación real de las 28 preguntas](docs/vllm_cpu_evidence.json).
- [Evaluación de Ollama con Qwen3 1.7B](data/eval_results_qwen17_pilot.csv).
  Se probaron 20 preguntas. Hubo 16 respuestas HTTP 200, 4 errores de
  ejecución, 9 citas coincidentes y 1 rechazo correcto de 3 preguntas fuera
  del artículo. El promedio de las respuestas HTTP 200 fue de 46.7 s.
  Dos de los errores fueron por tiempo de espera.
- Las métricas automáticas comparan sección o página. En la revisión de
  ejemplos, el modelo identificó técnicas de prompting descritas en la
  introducción y se equivocó en el año de publicación.

La demo en Windows usa Ollama 0.11.11 con Qwen3 0.6B para ajustarse a la RAM
disponible. La evaluación cubrió las 28 preguntas con 27 respuestas HTTP 200
y un error de formato JSON del modelo. De las 25 preguntas respondibles,
9 recibieron citas y 6 tuvieron al menos una cita en la sección o página
esperada. El modelo rechazó correctamente 2 de las 3 preguntas fuera del
artículo. Las respuestas HTTP 200 tardaron 28.9 s en promedio.
En la revisión manual, identificó la capacidad de IN3 de hacer preguntas
aclaratorias y atribuyó un título incorrecto al artículo.

- [Resultados de Qwen3 0.6B por pregunta](data/eval_results_real_cpu.csv).
- [Procedimiento para repetir la evaluación](HANDOFF.md).

La revisión posterior por ngrok confirmó tres consultas bibliográficas con
citas a la página 1: título, los ocho autores y revista con fecha de publicación.
El API tardó entre 200 y 722 ms en esas consultas. Estas respuestas se extraen
de la primera página indexada. Para preguntas de contenido, el perfil CPU
expande términos de búsqueda en español para BM25 y prioriza oraciones que
comparten términos o nombres técnicos con la pregunta. Si Ollama no responde,
el agente muestra como cita textual un pasaje con coincidencias suficientes
o indica que no encontró evidencia.

El conjunto complementario contiene 15 preguntas de contenido y 3 fuera del
alcance. Las respuestas de referencia permiten revisar exactitud factual
además de la ubicación de las citas.

| Evaluación complementaria en el perfil CPU de la demo | Resultado |
| --- | ---: |
| Consultas HTTP 200 | 18/18 |
| Preguntas de contenido con una cita | 15/15 |
| Cita en la página prevista | 12/15 |
| Respuestas respaldadas por la cita y suficientes según la revisión manual | 14/15 |
| Preguntas fuera de alcance rechazadas | 3/3 |
| Latencia media del API | 16.8 s |

La revisión de contenido aceptó pasajes que responden en otras páginas del
survey. La respuesta sobre ReAct menciona la combinación de razonamiento y
acción, pero omite cómo se alternan y no da un ejemplo. Once respuestas
de contenido muestran citas textuales y cuatro extraen datos explícitos.
La corrida se reanudó tras reiniciar WSL. Se repitieron cinco consultas de
contenido después de corregir la extracción de datos numéricos y el manejo
de fallos de búsqueda. Estas cifras corresponden al conjunto complementario.

En este equipo, la prueba de vLLM simultáneo y el resto del stack interrumpió
WSL. La evaluación local por fases y la prueba simultánea en GitHub
Actions conservan la evidencia de recuperación con vLLM.

- [Preguntas complementarias](data/eval_questions_holdout.jsonl).
- [Respuestas de referencia](data/eval_expected_holdout.csv).
- [Respuestas y citas de la evaluación complementaria](data/eval_quality_holdout.csv).

### Validación local en Windows con Docker Engine en WSL (29-nov-2026)

Docling procesó el PDF en CPU y OpenSearch indexó 513 fragmentos.
Pasaron las consultas de chat y pregunta única, el acceso autenticado a
`/admin/stats` y los cinco healthchecks de Docker. Los cinco contenedores
usaron en conjunto aproximadamente 1.25 GiB de memoria después de la evaluación.

| Recuperación con `FAKE_MODELS=true` | Hit@5 | MRR@5 |
| ---------------------------------- | ----: | ----: |
| BM25                               | 42.86 % | 0.239 |
| Vectores simulados                 | 14.29 % | 0.039 |
| Híbrida (RRF)                      | 25.00 % | 0.150 |

Las 28 consultas end-to-end terminaron sin errores HTTP. Se obtuvieron 6
citas coincidentes (21.43 %) y 0 de 3 rechazos esperados. Estos resultados
validan la ejecución local con modelos simulados.
Ver [resultados por pregunta](data/eval_results_fake_windows.csv).

---

## 9. Persistencia y caché

### Esquema PostgreSQL

```mermaid
erDiagram
  conversations ||--o{ messages : "contiene"
  conversations ||--o{ runs     : "genera"
  conversations {
    uuid       id PK
    timestamp  created_at
    timestamp  last_seen
  }
  messages {
    uuid       id PK
    uuid       conversation_id FK
    text       role "user|assistant"
    text       content
    timestamp  created_at
  }
  runs {
    uuid       id PK
    uuid       conversation_id FK
    text       mode "chat|single"
    text       question
    text       answer
    int        input_tokens
    int        output_tokens
    int        latency_ms
    int        retrieval_ms
    bool       cache_hit
    text       model
    text_array retrieved_chunk_ids
    text       error
    timestamp  created_at
  }
```

**Qué guarda cada tabla**

- `conversations`: una por sesión de chat (`last_seen` para expirar).
- `messages`: historial persistente (además del short-term en Redis).
- `runs`: una fila por cada `/ask`, **incluso las que fallan** — `error` se
  llena y la fila se cuenta en `/admin/stats.errors`.

### Redis (`backend/backend/cache.py`)

| Uso                   | Patrón de llave                       | TTL         |
| --------------------- | ------------------------------------- | ----------- |
| Historial de chat     | `chat:<session_id>`                   | 24 h        |
| Respuesta single      | `answer:single:<question lowercased>` | 10 min      |
| Rate limit por IP     | `rl:<ip>:<ventana>`                   | 60 s (+5)   |
| Caché de retrieval    | `retrieve:<modelo>:<reranker>:<k>:<q>`| 1 h         |

Rate limit: 30 req/min por IP (devuelve HTTP 429).

### Latencia con y sin caché

Script: `scripts/bench_cache.py --n 10`.

**Medición de hoy con `FAKE_MODELS=true`** (5 preguntas, limitado por el
rate limit de 30 req/min):

| Escenario   | avg ms | p95 ms |
| ----------- | ------ | ------ |
| Sin caché   |    8.9 |   31.1 |
| Con caché   |    1.0 |    1.2 |

El caché divide la latencia por ~9×. Esta relación **se conserva con modelos
reales**; lo que cambia es el "sin caché" (sube a cientos o miles de ms por
la llamada al LLM).

La latencia histórica de 78 s corresponde a la consulta sobre LOMAR
en Ollama. La comparación de caché disponible corresponde a las corridas
simuladas de esta sección.

**Medición en Windows/WSL con `FAKE_MODELS=true` (29-nov-2026, 10 preguntas):**

| Escenario | Promedio (ms) | p95 (ms) |
| --------- | ------------: | -------: |
| Sin caché | 135.4 | 492.1 |
| Con caché | 11.2 | 22.0 |

---

## 10. Panel `/admin`

Autenticación por header `X-Admin-Token`; el token se guarda en
`sessionStorage` del navegador.

**KPIs** (`backend/backend/db.py::stats`):

- `runs` totales.
- `input_tokens` y `output_tokens` totales (de `result.usage()` de Pydantic AI).
- `avg_latency_ms` y `p95_latency_ms` (p95 con `percentile_cont`).
- `avg_retrieval_ms` (tiempo del paso `agent.run_sync`).
- `cache_hit_rate` (AVG booleano).
- `errors` (filas con `error IS NOT NULL`).
- `activity`: conteo por hora en las últimas 24 h, se grafica como barras.

**Tabla "corridas recientes"**: hora, modo, pregunta, respuesta, tokens
in/out, latencia, cache hit y mensaje de error cuando aplica (filas en rojo).

**Filtros**: hoy el panel muestra todo; `limit` es ajustable por querystring
(`/admin/runs?limit=200`).

**Evidencia textual hoy con FAKE_MODELS=true** (92 runs totales: 50 del seed
+ 42 de smokes y evals de hoy; ver [`docs/admin_stats.json`](docs/admin_stats.json)
y [`docs/admin_runs_sample.json`](docs/admin_runs_sample.json)):

| KPI               | Valor      |
| ----------------- | ---------- |
| `runs`            | 92         |
| `input_tokens`    | 38 381     |
| `output_tokens`   | 10 421     |
| `avg_latency_ms`  | 1 034      |
| `p95_latency_ms`  | 2 982      |
| `cache_hit_rate`  | 15.2 %     |
| `errors`          | 2          |

![Panel /admin con 92 corridas](docs/admin.png)

Reproducir los datos de prueba:
```bash
docker compose -f infra/docker-compose.yml --env-file .env exec api \
  python /app/scripts/seed_runs.py 50
```
Luego abrir `http://localhost:5173/admin` con el `ADMIN_TOKEN` del `.env`.

---

## 11. Interfaz (React)

- `/` **Chat con historial**: burbujas, citas debajo de cada respuesta del
  asistente, spinner mientras espera. `session_id` persiste en memoria del
  componente; el backend abre/actualiza la fila `conversations`.
- `/single` **Caja única**: sin historial; muestra `cache HIT / cache miss`
  y latencia reportada por el backend; si `found_in_paper=false`, añade
  "Sin evidencia en el artículo." en gris.
- `/admin` KPIs, gráfica de actividad y tabla de corridas (ver sección 10).

**Estados de carga y error**: cada vista tiene `busy` y muestra un bubble
"…" mientras espera; errores (HTTP != 200) salen como banner rojo en la
parte inferior.

Build: `cd frontend && npm install && npm run build`. Dev server: `npm run dev`
(o levantado por el perfil default del compose en `http://localhost:5173`).

---

## 12. Instalación reproducible

### Requisitos

- Docker Desktop con Compose 2.30 o superior.
- `make` (viene con Xcode CLT en macOS).
- Node 20 **solo si** vas a correr el frontend fuera de Docker.
- Python 3.12 **solo si** vas a correr scripts fuera de Docker.

### Variables de `.env`

Copiar la plantilla y editar:

```bash
cp .env.example .env
```

| Variable            | Default (dev)                                  | Para qué sirve                                 |
| ------------------- | ---------------------------------------------- | ---------------------------------------------- |
| `FAKE_MODELS`       | `true`                                         | Toggle de modelos falsos ↔ reales.             |
| `PAPER_PATH`        | `resources/article.pdf`                        | PDF a ingerir.                                  |
| `EMBED_URL`         | `http://vllm-embed:8000/v1`                    | Endpoint de embeddings (vLLM).                 |
| `EMBED_MODEL`       | `nvidia/Nemotron-3-Embed-1B-BF16`              | Nombre del modelo de embeddings.               |
| `EMBED_DIM`         | `1024`                                         | **No cambiar** sin reindexar.                   |
| `RERANK_URL`        | `http://vllm-rerank:8000/v1`                   | Endpoint del reranker.                         |
| `RERANK_MODEL`      | `nvidia/llama-nemotron-rerank-1b-v2`           | Nombre del reranker.                           |
| `USE_RERANKER`      | `true`                                         | Apagar si el reranker no corre.                |
| `VLM_URL`           | `http://vllm-vlm:8000/v1`                      | Endpoint del VLM (Qwen2.5-VL).                 |
| `VLM_MODEL`         | `Qwen/Qwen2.5-VL-7B-Instruct`                  | Nombre del VLM.                                |
| `OLLAMA_URL`        | `http://host.docker.internal:11434`            | Dónde está Ollama (nativo).                    |
| `LLM_MODEL`         | `nemotron-3-nano:4b`                           | Modelo generador en Ollama.                    |
| `POSTGRES_*`        | (en `.env`)                                    | Credenciales de Postgres.                      |
| `REDIS_URL`         | `redis://redis:6379/0`                         | Redis.                                         |
| `OPENSEARCH_URL`    | `http://opensearch:9200`                       | OpenSearch.                                    |
| `ADMIN_TOKEN`       | (cambiar antes de demo)                        | Token del header `X-Admin-Token`.              |
| `NGROK_AUTHTOKEN`   | vacío                                          | Para el perfil `tunnel` (demo).                |

> No hay secretos reales en el `.env.example`; son placeholders de dev.

### Modelos falsos (hoy, cualquier Mac)

```bash
cp .env.example .env          # FAKE_MODELS=true
make smoke                    # levanta, ingesta, 1 pregunta por modo, chequea /admin
```

Abrir:

- Backend: http://localhost:8000/healthz
- UI (si levantas frontend): http://localhost:5173

Para levantar la UI (no la mete `make smoke`):

```bash
make up
```

### Modelos reales en CPU (Windows con WSL 2)

En Ubuntu con Docker Engine en ejecución, prepara Ollama y levanta el stack
desde la raíz del repositorio:

```bash
cp -n .env.example .env
export CPU_LLM_MODEL=qwen2.5:1.5b
bash scripts/start_ollama_wsl_cpu.sh
make up-cpu
```

Este perfil usa `vLLM 0.19.1` para generar los embeddings del índice cuando
todavía no existe y Ollama para generar respuestas. La demo usa
`qwen2.5:1.5b`. Con un
índice listo, el API sirve consultas nuevas con un proceso de Transformers
que usa los mismos pesos E5 y mean pooling. Esa configuración reduce la
memoria simultánea. El archivo `.env` se conserva y el índice de CPU
`paper_chunks_cpu` es independiente del índice simulado.
Con memoria suficiente, `CPU_EMBED_SERVER=vllm make up-cpu` mantiene vLLM
activo para las consultas nuevas.

En la computadora de la demo pública se usa `CPU_EMBED_SERVER=lexical`
para dejar memoria libre a Ollama. Este modo busca por BM25 en OpenSearch
y recupera secciones directamente del corpus procesado por Docling.
`CPU_EMBED_SERVER=transformers` y `CPU_EMBED_SERVER=vllm` habilitan
la búsqueda híbrida en el perfil CPU.

En una [ejecución de GitHub Actions](https://github.com/herveynavarro04/fuzzy-octo-happiness/actions/runs/46358786148),
ambos servidores CPU atendieron la misma consulta de chat sin caché. Durante
esa consulta vLLM completó una llamada de embeddings y Ollama generó
35 tokens. La respuesta sobre IN3 citó la página 37 y tomó 17.5 s en el API.
[Registro de la consulta](docs/concurrent_cpu_evidence.json).

En la demo CPU, las consultas sobre el tema, el abstract y la conclusión
buscan secciones en el PDF indexado. El agente combina esos pasajes con la
búsqueda del perfil activo y solicita a Ollama una respuesta con citas. Solo
incorpora el turno anterior a la búsqueda en seguimientos explícitos.
Si los embeddings tardan demasiado, la búsqueda puede seguir por BM25.
Ollama tiene hasta 50 s para generar. Si agota ese tiempo o su respuesta
carece de referencias, el agente puede mostrar un pasaje recuperado o
explicar que no encontró evidencia suficiente. Las preguntas bibliográficas
añaden al contexto la primera página. Las preguntas de resultados añaden
pasajes de los apartados de resultados, discusión o conclusión que existan
en el índice. Ollama sintetiza la respuesta a partir del contexto recuperado.

Se verificaron cuatro consultas en el chat público sobre resultados,
ventajas de la colaboración multiagente, criterios de selección y EASYTOOL.
Los registros de PostgreSQL confirman que Qwen2.5 generó entre 40 y 85 tokens
de salida por consulta. Las respuestas citaron pasajes del PDF y el API
tardó entre 14.3 y 49.2 s en estos casos.
[Registro de generación en la demo pública](docs/live_generation_evidence.json).

Para medir el flujo real por lotes con vLLM, ejecuta `make eval-cpu-real`.
La primera fase usa vLLM y OpenSearch para recuperar los pasajes y guardar en
Redis el contexto de las 28 preguntas. La segunda apaga vLLM, reutiliza ese
contexto y genera las respuestas con Ollama. Se registra el contexto recuperado
y las respuestas. La ventana de caché de retrieval es de una hora.

### Modelos reales con CUDA

Consulta [el procedimiento de ingesta y evaluación](HANDOFF.md) para usar los
perfiles CUDA con los modelos NVIDIA y Qwen-VL originales. La sección 15
recoge cómo se sirvieron los modelos en la demo anterior desde la Mac.

---

## 13. Docker y ngrok

Un solo `docker-compose.yml` con 4 perfiles:

| Perfil     | Servicios                                  | Levanta con                                      |
| ---------- | ------------------------------------------ | ------------------------------------------------ |
| *(default)*| postgres, redis, opensearch, api, frontend | `docker compose up -d`                           |
| `models`   | vllm-embed, vllm-rerank                    | `--profile models up -d`                         |
| `ingest`   | vllm-vlm (Qwen2.5-VL)                      | `--profile ingest up -d` (encender solo durante ingesta) |
| `tunnel`   | ngrok                                      | `--profile tunnel up -d`                         |

**Healthchecks** (en `infra/docker-compose.yml`):

- `postgres`: `pg_isready` cada 5 s.
- `redis`: `redis-cli ping` cada 5 s.
- `opensearch`: `curl /_cluster/health` espera `green|yellow` cada 10 s.
- `api`: `curl -sf http://localhost:8000/healthz`, cada 10 s con `start_period=15s`.
- `frontend`: `wget -qO- http://127.0.0.1:5173/`, cada 10 s con `start_period=15s`.

**Volúmenes persistentes**: `pgdata`, `osdata`, `hfcache`, `datavol`
(el último guarda `chunks.jsonl`, `embeddings.jsonl`, `figures/`).

**Ollama NO va en el compose** — corre nativo en el host para usar la GPU
de Apple. Es la única excepción al "un solo `docker compose up`" y está
justificada: Docker Desktop en macOS no expone Metal.

### ngrok (demo)

1. **Token de ngrok.** Crea cuenta en https://dashboard.ngrok.com/signup (gratis),
   copia tu *Authtoken* y pégalo en `.env`:

   ```bash
   sed -i '' "s|^NGROK_AUTHTOKEN=.*|NGROK_AUTHTOKEN=<TU_TOKEN>|" .env
   ```

2. **Levantar el stack principal** (si no está arriba):

   ```bash
   make up-cpu
   ```

3. **Levantar el túnel**:

   ```bash
   docker compose -f infra/docker-compose.yml --env-file .env --profile tunnel up -d --no-deps ngrok
   ```

4. **Ver la URL pública en el dashboard local de ngrok**:

   ```bash
   open http://localhost:4040
   ```

   En *Status → Tunnels* verás la URL `https://xxxx.ngrok-free.app`.
   Pégala en cualquier navegador: carga el chat, `/single` y `/admin`.

   ![Dashboard local de ngrok con el túnel activo](docs/ngrok_evidencia.png)

   La [verificación del túnel en Windows](docs/ngrok_cpu_evidence.json)
   registra HTTP 200 en React y en el API con modelos reales. El acceso
   público a las estadísticas sin token recibió HTTP 401.

5. **Apagar el túnel**:

   ```bash
   docker compose -f infra/docker-compose.yml --env-file .env --profile tunnel stop ngrok
   ```

**Antes de la demo:** cambia `ADMIN_TOKEN` por uno fuerte y recrea el API:

```bash
NEW=$(openssl rand -hex 32)
sed -i '' "s|^ADMIN_TOKEN=.*|ADMIN_TOKEN=$NEW|" .env
docker compose -f infra/docker-compose.yml --env-file .env up -d --wait --force-recreate api
```

No publiques la URL de ngrok antes de tiempo — `/admin` queda expuesto
(protegido por token, pero mejor no tentar la suerte).

---

## 14. Puntos extra

| Feature                              | Dónde                                                                   | Evidencia                                         |
| ------------------------------------ | ----------------------------------------------------------------------- | ------------------------------------------------- |
| Reranking | `retrieval/retrieval/retrieve.py`, bandera `USE_RERANKER` | Sección 6. Comparación con y sin reranking en CPU. |
| VLM para figuras | `retrieval/retrieval/clients.py::VLMClient` + `ingest.py stage_figures` | Figura 4 extraída y descrita en CPU (sección 5). |
| Streaming de respuestas              | No implementado (Pydantic AI 0.4.11 soporta `run_stream`).              | TODO opcional si sobra tiempo.                    |
| LLM-as-judge para evaluación         | No implementado.                                                        | TODO opcional.                                    |

---

## 15. Limitaciones y trabajo futuro

### Sustitución de vLLM en la demo: justificación

**Qué pasó.** En la demo del 25-nov, los tres modelos previstos para vLLM se ejecutaron con los cambios de esta tabla:

| Modelo                    | Servidor planeado | Servidor en demo | Por qué el cambio                                                                 |
| ------------------------- | ----------------- | ---------------- | --------------------------------------------------------------------------------- |
| Nemotron-3-Embed-1B       | vLLM              | **llama.cpp**    | vLLM no levantó en macOS/Apple Silicon (ver detalle abajo).                       |
| llama-nemotron-rerank-1b-v2 | vLLM            | **desactivado** (`USE_RERANKER=false`) | La [model card](https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2) solo lista GPUs NVIDIA en Linux; sin backend viable en macOS. |
| Qwen2.5-VL-7B-Instruct    | vLLM              | **Ollama**       | Mismo motivo que embed; Ollama ya está nativo en la Mac.                          |
| Nemotron-3-Nano 4B        | Ollama            | Ollama ✅         | Sin cambios.                                                                      |

**Por qué consideramos que la sustitución es aceptable:**

1. **vLLM está configurado en el repositorio.** Los perfiles `models` e
   `ingest` solicitan GPU a Docker y comparten una caché de Hugging Face.
   Embeddings y reranking usan vLLM 0.25.0. El reranker carga la plantilla
   recomendada por NVIDIA. Queda por verificar el arranque de estos perfiles
   y la calidad del reranking con una GPU compatible.

2. **El contrato con el resto del sistema es la API OpenAI-compat**, no vLLM.
   El cliente en `retrieval/retrieval/clients.py` hace POST plano a
   `/v1/embeddings`, `/v1/score` y `/v1/chat/completions` contra las URLs de
   `.env`. llama.cpp y Ollama exponen esa misma API, por lo que la sustitución
   se hizo **cambiando únicamente `EMBED_URL` y `VLM_URL` en `.env` — cero
   líneas de código tocadas**. El día que vLLM arranque en una máquina Linux
   con GPU NVIDIA, se vuelven a apuntar las URLs y funciona sin diff.

3. **El riesgo estaba identificado y documentado desde el inicio.** El
   documento de división de tareas (24-nov, `resources/Agente RAG…pdf`,
   sección "Riesgos y cómo reducirlos") lo marca como el riesgo #1 y asigna
   a Miguel "si falla, guardar evidencia y consultar al profe". El plan de
   contingencia ya anticipaba esta situación.

4. **El reranker se desactivó porque el modelo específico
   `llama-nemotron-rerank-1b-v2` requiere GPU NVIDIA y no tiene sustituto
   directo con la misma API.** La bandera `USE_RERANKER` existe justamente
   para apagarlo sin cambiar el flujo de `retrieve()`.

En la Mac, la búsqueda híbrida sin reranker obtuvo 85.71 % de Hit@5.
En Windows se midió el efecto de activar reranking con otros modelos.
La sección 6 indica qué modelos y corpus se usaron en cada corrida.

**Trabajo futuro (vLLM):**
- Probar vLLM en una máquina Linux con GPU NVIDIA o en Colab con T4/A100,
  usando exactamente el perfil `models` del compose actual.
- Benchmarkear la diferencia híbrida vs híbrida+rerank con números reales.

### Otras limitaciones

- **LLM 4B**: suficiente para RAG con contexto citado, pero puede confundir
  referencias largas. Un nano-30B subiría la calidad a cambio de 10 GB más
  de RAM y respuestas mucho más lentas.
- **Chunks de referencias dominan**: el PDF tiene 10+ páginas de referencias;
  BM25 las favorece para preguntas genéricas. Se podría filtrar por
  `section ILIKE '%References%'` o reducir su peso en RRF.
- **Qwen-VL es caro**: ~15 GB en memoria. Si no cabe, correr la etapa
  `figures` en Colab y copiar `chunks.jsonl` actualizado.
- **Rate limit en memoria del contenedor único**: funciona para la demo;
  si se escalara a varias réplicas habría que moverlo a Redis-only con
  `INCRBY`/`EXPIRE` en Lua.
- **Admin sin filtros**: hoy muestra todo; se podría añadir filtro por
  modo, por error y por rango de fechas.

---

## 16. Contribuciones

| Integrante          | Entregable                                                                                       |
| ------------------- | ------------------------------------------------------------------------------------------------ |
| **Hervey Navarro**  | Monorepo completo, contratos Pydantic, compose con 4 perfiles, ingesta Docling, clientes HTTP (embed/rerank/VLM), OpenSearch + retrieve híbrido RRF + rerank, agente Pydantic AI, FastAPI con `/ask` y `/admin`, frontend React, `make smoke` verificado con el PDF real, scripts `seed_runs.py`, `eval.py`, `eval_retrieval.py`, `eval_answers.py`, `bench_cache.py`, `README.md` y `HANDOFF.md`. |
| **Miguel**          | Descarga de modelos, levantar vLLM (embed + rerank) y Ollama nativo, ingesta real sobre el PDF, pasar a `FAKE_MODELS=false`, **15+ preguntas de evaluación**, correr `eval_retrieval.py` y `eval_answers.py`, pegar tablas en README, capturas (`docs/admin.png`, `docs/evidencia_q1.png`), medir RAM total, demo con ngrok. |
