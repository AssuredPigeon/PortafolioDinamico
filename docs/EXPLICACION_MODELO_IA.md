# Análisis Técnico Exhaustivo del Modelo de Inteligencia Artificial: `PortfolioReadmeNet`

> **Documento Técnico de Referencia**  
> **Proyecto:** Portafolio Dinámico Auto-actualizable  
> **Módulo:** `backend/ml/` (`network.py`, `tokenizer.py`, `predictor.py`, `train.py`, `repo_inspector.py`)  
> **Framework:** PyTorch `2.6.0+cpu` puro (`torch.nn`)  

---

## 1. Motivación, Filosofía y Requisitos

### 1.1 El Problema a Resolver
El portafolio requiere generar descripciones técnicas concisas, precisas y representativas para cada repositorio sincronizado desde GitHub (**Requisito RF2**, correspondiente a la **Actividad F** del cronograma EDT). 

Los repositorios reales presentan tres problemas comunes:
1. **Descripciones originales vacías o escuetas** en la metadata de GitHub.
2. **READMEs extensos** llenos de instrucciones de instalación (`git clone`, `npm install`), tablas de contenido, insignias decorativas (*badges*) y licencias.
3. **Plantillas por defecto sin editar** (por ejemplo, el README base de *Laravel*, *NestJS*, *Create React App* o *Expo*), las cuales no describen el proyecto del autor, sino el framework que usó.

### 1.2 ¿Por qué una Red Neuronal Propia en PyTorch y no una API Comercial (OpenAI / Gemini)?
| Criterio | API de LLM Comercial (OpenAI, Claude, etc.) | Modelo Propio `PortfolioReadmeNet` (PyTorch) |
|---|---|---|
| **Costo financiero** | Recurrente por cada petición/token. Inviable para presupuesto escolar sin cuota (\$0 en APIs). | **Sin costo por petición o token** de API comercial durante la inferencia local *(no incluye costos de desarrollo, infraestructura ni alojamiento)*. |
| **Riesgo de Alucinación** | **Moderado–Alto si no se restringe.** Pueden generar información no respaldada por el repositorio si no se acota estrictamente el contexto. | **Bajo en el extractor neuronal**. El componente extractivo no genera texto nuevo (solo selecciona oraciones existentes), aunque la inspección estática de respaldo puede producir inferencias heurísticas inexactas. |
| **Disponibilidad** | Depende de conexión a internet, cuotas y API keys vigentes para cada llamada LLM. | **Inferencia local**. El modelo en PyTorch corre localmente en CPU sin depender de APIs comerciales de IA (la sincronización desde GitHub sí requiere conectividad). |
| **Latencia** | ~800 ms – 3000 ms por petición HTTP externa *(estimado de referencia)*. | **Orden de decenas de milisegundos** en CPU *(medición operacional vía `time.perf_counter()`, sin benchmark formal aislado de hardware)*. |
| **Valor Académico** | Llamada a un endpoint HTTP externo (pocas líneas de código). | **Diseño completo de arquitectura**, tensores, gradientes y funciones de pérdida. |

---

## 2. Enfoque Teórico: Resumen Extractivo vs. Abstractivo

El modelo no utiliza *generación abstractiva* (escribir texto nuevo desde cero como GPT), sino **Resumen Extractivo Asistido por Redes Neuronales**:
1. El documento `README.md` se segmenta en oraciones individuales candidatas.
2. Cada oración se proyecta a un espacio vectorial combinando su significado semántico con métricas estructurales del proyecto.
3. La red neuronal calcula una **probabilidad de saliencia** $\hat{y} \in [0, 1]$ para cada oración.
4. El sistema ensambla las oraciones con mayor puntaje respetando el orden narrativo original del autor, logrando un resumen técnico fiel y legible de hasta 330 caracteres.

---

## 3. Arquitectura del Modelo: `PortfolioReadmeNet`

La arquitectura es una **red neuronal híbrida y multitarea** de dos ramas combinadas:

```mermaid
flowchart TD
    subgraph Entrada ["1. Entrada Dual por Oración"]
        Tokens["Tokens de la oración<br/>Tensor Long [batch, 36]"]
        Feats["Características estructurales<br/>Tensor Float [batch, 6]"]
    end

    subgraph RamaNLP ["2. Rama Léxico-Secuencial (NLP)"]
        Tokens --> Emb["nn.Embedding(vocab=1284 prod / 1098 val, dim=32, pad=0)"]
        Emb --> Drop1["nn.Dropout(0.35)"]
        Drop1 --> BiLSTM["nn.LSTM Bidireccional<br/>(input=32, hidden=32, layers=1)<br/>Salida: 64 dim"]
        BiLSTM --> Attn["SelfAttentionPooling(hidden=64)<br/>Proyección Tanh + Máscara <PAD>"]
        Attn --> TextVec["Vector Semántico Contextual<br/>[batch, 64]"]
    end

    subgraph RamaStruct ["3. Rama Estructural"]
        Feats --> DenseF["nn.Linear(6, 24)"]
        DenseF --> LNormF["nn.LayerNorm(24)"]
        LNormF --> GeluF["nn.GELU()"]
        GeluF --> StructVec["Vector Estructural<br/>[batch, 24]"]
    end

    subgraph Fusion ["4. Fusión Multimodal"]
        TextVec --> Cat["torch.cat([TextVec, StructVec])<br/>[batch, 88 dim]"]
        StructVec --> Cat
        Cat --> Drop2["nn.Dropout(0.35)"]
        Drop2 --> DenseFuse["nn.Linear(88, 32)"]
        DenseFuse --> LNormFuse["nn.LayerNorm(32)"]
        LNormFuse --> GeluFuse["nn.GELU()"]
        GeluFuse --> SharedVec["Representación Latente Compartida<br/>[batch, 32]"]
    end

    subgraph Salidas ["5. Cabezas de Inferencia Multitarea"]
        SharedVec --> HeadSal["salience_head: nn.Linear(32, 1)<br/>(Relevancia como resumen)"]
        SharedVec --> HeadProj["project_head: nn.Linear(32, 1)<br/>(Clasificación de proyecto)"]
    end
```

### 3.1 Detalle de la Capa de Auto-Atención (`SelfAttentionPooling`)
Para no perder información al promediar palabras, se implementó un mecanismo de atención:
$$\text{score}_t = W_2 \tanh(W_1 h_t)$$
Donde $h_t \in \mathbb{R}^{64}$ es la salida del BiLSTM para el token $t$. Las posiciones donde el token es `<PAD>` se enmascaran con $-10^9$ antes de aplicar la función Softmax:
$$\alpha_t = \frac{\exp(\text{score}_t)}{\sum_{j=1}^{T} \exp(\text{score}_j)}$$
El vector semántico final de la oración es el promedio ponderado:
$$c = \sum_{t=1}^{T} \alpha_t h_t$$
El mecanismo aprende a ponderar las representaciones contextuales de los tokens según la información que resulta relevante para construir el vector de la oración. En consecuencia, ciertos términos técnicos pueden recibir pesos $\alpha_t$ elevados, aunque esto depende de los parámetros aprendidos y no constituye una garantía matemática de importancia semántica o causal (véase la limitación metodológica en la Sección 7.1).

### 3.2 Las 6 Características Estructurales
Calculadas en `extract_sentence_features()`:
1. **Posición relativa inversa ($[0, 1]$):** Las oraciones en el primer tercio del README reciben valores cercanos a 1.0; las del final, cercanos a 0.0.
2. **Longitud óptima:** Puntaje 1.0 para oraciones de entre 8 y 34 palabras. Penaliza oraciones de 2 palabras o párrafos de 80 palabras.
3. **Coincidencia con el Stack:** Proporción de lenguajes (`languages`), temas (`topics`) o nombre del repositorio que aparecen en la oración.
4. **Densidad de vocabulario arquitectónico:** Conteo normalizado de términos como *sistema, API, REST, pipeline, bot, dashboard, autenticación, microservicios*.
5. **Señal de Boilerplate:** Valor binario (1.0) si contiene frases de instalación o plantillas genéricas.
6. **Proporción de caracteres alfabéticos:** Penaliza líneas repletas de símbolos, comandos de consola o URLs.

---

## 4. Pipeline de Preprocesamiento y Filtro Anti-Boilerplate

El módulo [`tokenizer.py`](file:///c:/Users/danie/Desktop/tareas/uabc/7semestre/proyec/portafolioDinamico/backend/ml/tokenizer.py) realiza las siguientes transformaciones antes de que los tensores toquen la red:

1. **Eliminación de ruido sintáctico:** Remueve bloques de código cercados (` ```...``` `), tablas HTML/Markdown, insignias (*badges*) y enlaces con sintaxis `[![]()]()`.
2. **Detección temprana de plantillas conocidas:** Si el texto contiene firmas como:
   - *"Laravel is a web application framework with expressive, elegant syntax"*
   - *"Welcome to your Expo app"*
   - *"This project was bootstrapped with Create React App"*
   - *"A progressive Node.js framework for building efficient"*
   El preprocesador las descarta inmediatamente para no engañar a la red neuronal.
3. **Segmentación de oraciones:** Divide el texto respetando abreviaturas comunes y elimina encabezados y comandos de terminal (`npm`, `pip`, `dotnet`, `docker`).
4. **Tokenización y Vocabulario:** Convierte las palabras a índices numéricos con longitud fija de 36 tokens (`max_seq_len = 36`).

---

## 5. El Mecanismo de Salvaguarda: Inspector Profundo de Código

¿Qué sucede si un proyecto no tiene `README.md` o este fue descartado por ser una plantilla genérica?
El modelo delega la tarea a [`repo_inspector.py`](file:///c:/Users/danie/Desktop/tareas/uabc/7semestre/proyec/portafolioDinamico/backend/repo_inspector.py):

1. Realiza una **inspección estática de la estructura de archivos**:
   - Lee `package.json`, `composer.json`, `requirements.txt`, `.csproj`, `schema.prisma`.
   - Detecta frameworks (`FastAPI`, `Laravel`, `ASP.NET Core`, `.NET MAUI`, `NestJS`).
   - Identifica entidades de base de datos, controladores y rutas.
2. Genera una **síntesis técnica determinista bilingüe (`ES | EN`)**:
   - *Ejemplo real:* Si el repo es `animeExplorerContSol`, detecta Blade, Laravel y controladores, generando: *"Aplicación web interactiva desarrollada con Laravel y vistas Blade para exploración de catálogo multimedia..."*
3. De esta forma, el inspector proporciona una **alternativa determinista de respaldo** cuando el README no aporta información suficiente, basada en los archivos, manifiestos y dependencias detectados en el repositorio.

---

## 6. Entrenamiento en Dos Fases, Auditoría de Consistencia y Experimentos (`PortfolioReadmeNet` v2)

El modelo fue entrenado en [`train.py`](file:///c:/Users/danie/Desktop/tareas/uabc/7semestre/proyec/portafolioDinamico/backend/ml/train.py) y auditado mediante [`audit_ablation.py`](file:///c:/Users/danie/Desktop/tareas/uabc/7semestre/proyec/portafolioDinamico/backend/ml/audit_ablation.py) (reporte en [`ablation_audit_report.json`](file:///c:/Users/danie/Desktop/tareas/uabc/7semestre/proyec/portafolioDinamico/backend/ml/artifacts/ablation_audit_report.json)):

- **Dataset supervisado (`dataset_readmes.json`):** 140 oraciones anotadas y balanceadas (`70` positivas / `70` negativas) en español e inglés, organizadas en **89 grupos `"repo_id"`** auditados en [`ablation_audit_report.json`](file:///c:/Users/danie/Desktop/tareas/uabc/7semestre/proyec/portafolioDinamico/backend/ml/artifacts/ablation_audit_report.json) (`repo_id_provenance_audit` y `stratified_group_5fold_cv`). La siguiente tabla cruzada reconcilia los 3 niveles de procedencia con la composición exacta de etiquetas:

| Nivel de Procedencia (`repo_id`) | Mixtos (`salient=1` y `0`) | Solo positivos (`salient=1`) | Solo negativos (`salient=0`) | Total Grupos (Oraciones) | Detalle verificado en `dataset_readmes.json` |
|---|---:|---:|---:|---:|---|
| **Comprobada** (mismo README real o plantilla oficial) | **4** *(14 orac.)* | **0** *(0 orac.)* | **12** *(23 orac.)* | **16** *(37 orac.)* | **4 mixtos comprobados:** `repo_dancelabo` (4), `repo_toros_analytics` (3), `repo_postgis_vial` (3), `repo_portafolio_nlp` (4). **12 plantillas negativas comprobadas:** `repo_laravel_tpl` (7), `repo_nextjs_tpl` (3), `repo_expo_tpl` (2), `repo_vite_tpl` (2), `repo_fonts_tpl` (2) y 7 plantillas oficiales unitarias. |
| **Unitaria** (sin emparejamiento entre clases) | **0** *(0 orac.)* | **33** *(34 orac.)* | **14** *(14 orac.)* | **47** *(48 orac.)* | **33 solo positivos:** 32 proyectos positivos unitarios + `repo_go_sec_cli` (2 en Go). **14 solo negativos:** 12 tareas/guías unitarias + `repo_autores_lab_java` (1) y `repo_powershell_git_guide` (1). |
| **Compatibilidad de stack** (emparejamiento inferido) | **26** *(55 orac.)* | **0** *(0 orac.)* | **0** *(0 orac.)* | **26** *(55 orac.)* | **26 mixtos emparejados:** 23 pares (1 pos + 1 neg = 46) y 3 tríos (`repo_grpc_kafka_pay`, `repo_telemed_webrtc`, `repo_crdt_collab` = 9) emparejados por lenguaje y longitud. |
| **Total verificado** | **30** *(69 orac.)* | **33** *(34 orac.)* | **26** *(37 orac.)* | **89** *(140 orac.)* | **Los 30 grupos mixtos provienen exactamente de 4 comprobados + 26 por compatibilidad (`group_overlap_across_folds = 0`).** |

> **Alcance de la agrupación:** El puntaje `89.28% ± 6.56%` en `StratifiedGroupKFold` es defendible bajo este protocolo de partición sin traslape entre grupos, pero **no demuestra por sí solo generalización a 89 repositorios independientes reales**, ya que 26 de los 30 grupos mixtos representan emparejamientos inferidos por compatibilidad de stack/longitud y no extracción documental directa de un mismo archivo `README.md`.

- **Protocolo de Entrenamiento en Dos Fases (`train.py`):**
  1. **Fase 1 (Validación sin fuga de vocabulario):** Sobre partición estratificada `80/20` (`112` train / `28` val, `seed=42`, `stem=False`), construye el vocabulario **exclusivamente sobre `train_records`** (**`validation_vocab_size = 1,098`** tokens) y selecciona la época óptima por `val_loss` mínimo (**Época 16**: `val_loss = 0.3429`, `val_salience_acc = 92.86%`, `val_salience_precision = 87.50%`, `val_salience_recall = 100.00%`, **`val_salience_f1 = 93.33%`**, `val_project_acc = 82.14%`).
  2. **Fase 2 (Refit final de producción con hiperparámetros congelados):** Con la época óptima congelada (`production_refit_epochs = 16`), reentrena desde cero sobre los **140 registros completos** con vocabulario completo (**`vocab_size = 1,284`** tokens) durante exactamente `16` épocas (`train_loss = 0.0548`, `train_acc = 99.29%`) para generar el artefacto final desplegado (`readme_model.pt` y `vocab.json`). *(Nota: `train_acc = 99.29%` es una métrica de ajuste en entrenamiento sobre los 140 registros y **no** representa rendimiento fuera de muestra o generalización).*
- **Función de Pérdida Multitarea:**
  $$\mathcal{L}_{\text{total}} = \text{BCEWithLogitsLoss}(\text{logits}_{\text{salience}}, y_{\text{salience}}) + 0.5 \times \text{BCEWithLogitsLoss}(\text{logits}_{\text{project}}, y_{\text{project}})$$

### 6.1 Validación Cruzada Agrupada (`StratifiedGroupKFold`, $K = 5$, 89 grupos, `ddof=1`)
Se ejecutó `StratifiedGroupKFold` sobre los 89 grupos construyendo el vocabulario únicamente dentro del subconjunto de entrenamiento de cada pliegue y verificando **`group_overlap_across_folds = 0`**:

| Métrica (Fuera de Muestra, $K=5$, DE muestral `ddof=1`) | `StratifiedGroupKFold` (89 grupos — **Sin fuga**) | `StratifiedKFold` (por oración) |
|---|---|---|
| **Validation Loss** | **0.4775 $\pm$ 0.1513** | 0.4216 $\pm$ 0.2533 |
| **Exactitud Saliencia** | **88.54% $\pm$ 6.94%** | 91.43% $\pm$ 6.96% |
| **Precisión Saliencia** | **84.97% $\pm$ 8.44%** | 87.62% $\pm$ 11.29% |
| **Recall Saliencia** | **94.29% $\pm$ 5.98%** | 98.57% $\pm$ 3.19% |
| **F1-Score Saliencia** | **89.28% $\pm$ 6.56%** | 92.35% $\pm$ 5.72% |
| **Exactitud Proyecto (`project_head`)** | **82.82% $\pm$ 1.92%** | 82.14% $\pm$ 12.88% |

> **F1 agrupado fuera de muestra:** **`89.28 % ± 6.56 %`** (pliegues: `100.00%`, `90.32%`, `82.76%`, `86.67%`, `86.67%`), constituyendo la métrica principal de evaluación fuera de muestra bajo el protocolo de agrupación utilizado.

### 6.2 Comparación Multi-Semilla: `SelfAttentionPooling` vs. `Mean Pooling`
Para analizar la estabilidad entre mecanismos de pooling sin fuga de vocabulario, se evaluaron ambas variantes bajo **5 semillas (`42, 7, 123, 256, 999`)** sobre particiones `80/20` idénticas (`train_vocab` únicamente, DE muestral `ddof=1`):

| Semilla | `Full` (`SelfAttentionPooling`) F1 | `Full` Val Loss | `Mean Pooling` F1 | `Mean Pooling` Val Loss | $\Delta$ F1 (`Full - Mean`) |
|---|---|---|---|---|---|
| `42` | 93.33% | 0.3429 | 96.55% | 0.1904 | -3.22 pp |
| `7` | 93.33% | 0.4061 | 93.33% | 0.4098 | 0.00 pp |
| `123` | 93.33% | 0.3969 | 93.33% | 0.4133 | 0.00 pp |
| `256` | 82.35% | 0.7280 | 82.35% | 0.7421 | 0.00 pp |
| `999` | **90.32%** | **0.4620** | 87.50% | 0.5460 | **+2.82 pp** |
| **Media $\pm$ DE muestral (`ddof=1`)** | **90.53% $\pm$ 4.76%** | **0.4672 $\pm$ 0.1518** | **90.61% $\pm$ 5.66%** | **0.4603 $\pm$ 0.2027** | **-0.08 pp $\pm$ 2.14 pp** |

**Interpretación metodológica:** No se observó una ventaja predictiva concluyente de `SelfAttentionPooling` sobre `Mean Pooling` en estas 5 semillas ($\Delta = -0.08\text{ pp} \pm 2.14\text{ pp}$ sobre particiones de $N_{\text{val}}=28$); sin embargo, dado que tampoco existe una prueba formal de equivalencia con margen preespecificado, no se reclama equivalencia estadística demostrada. `SelfAttentionPooling` se conserva como **decisión de diseño arquitectónico** para habilitar la exposición de pesos léxicos ($\alpha_t$) en la interfaz sin degradar el F1 promedio respecto a `Mean Pooling`.

### 6.3 Estudio de Ablación (*Ablation Study*, partición `seed=42`, vocabulario aislado en `train`)
Utilizando el mismo vocabulario `train`-only ($V = 1,098$) y la misma partición `seed=42` que la Fase 1 de `train.py`:

| Variante Arquitectónica | Best Epoch | Val Loss | Exactitud Saliencia | F1 Saliencia | $\Delta$ F1 vs `full` | $\Delta$ Loss vs `full` |
|---|---|---|---|---|---|---|
| **`full`** (`BiLSTM + SelfAttention + Estructura`) | 16 | **0.3429** | **92.86%** | **93.33%** | Referencia | Referencia |
| `mean_pool` (`BiLSTM + MeanPool + Estructura`) | 16 | 0.1904 | 96.43% | 96.55% | +3.22 pp | -0.1525 |
| `no_struct` (Solo rama léxico-secuencial) | 9 | 0.5826 | 85.71% | 86.67% | **-6.66 pp** | **+0.2397** |
| `only_struct` (Solo 6 variables estructurales) | 28 | 0.3321 | 85.71% | 85.71% | **-7.62 pp** | -0.0108 |

**Hallazgo:** La ablación con vocabulario aislado concuerda exactamente con la Fase 1 de `train.py` y `multi_seed[seed=42]` (`93.33%` F1, `val_loss = 0.3429`). Prescindir de la rama estructural (`no_struct`: `-6.66 pp`) o de la rama secuencial (`only_struct`: `-7.62 pp`) reduce el F1 respecto al modelo multimodal completo.

### 6.4 Experimento Controlado 2: Normalización Morfológica ES/EN (Resultado *No-Go* en Producción)
Se evaluó `stem_token()` (recorte por sufijos ES/EN protegiendo términos en `PROTECTED_TECH_TOKENS`) comparando el vocabulario sin normalizar (`stem=False`) frente a normalizado (`stem=True`):

* **Efecto en vocabulario y tokens desconocidos (`<UNK>` OOV):**
  * Vocabulario global de referencia (comparativa léxica): `1,284` $\rightarrow$ `1,200` tokens.
  * Tasa OOV promedio en 5-Fold `StratifiedGroupKFold` (89 grupos): `43.20%` $\rightarrow$ **`39.05%`** (**`-4.14 pp`**).
  * Tasa OOV promedio en Benchmark Externo ($N=24$): `30.17%` $\rightarrow$ **`25.53%`** (**`-4.64 pp`**).
* **Decisión Científica (*No-Go* en producción):** En el experimento controlado previo sobre `StratifiedGroupKFold`, activar `stem=True` redujo la tasa OOV pero desplomó el F1 (`82.72%`) al truncar sufijos que distinguen sustantivos descriptivos de arquitectura (*"configuración"*, *"implementación"*) de verbos imperativos de consola (*"configurar"*, *"instalar"*). Se mantuvo `stem: bool = False` por defecto.

### 6.5 Benchmark Externo de Sanidad ($N = 24$), Evaluación MMR Controlada (6 READMEs) y Análisis de Errores
Para mantener absoluta transparencia metodológica, se eliminó de `BOILERPLATE_PATTERNS` en `tokenizer.py` la regla `"práctica de laboratorio"` (que había surgido tras inspeccionar errores iniciales del conjunto externo). Asimismo, dado que los errores de estas 24 oraciones (`INDEPENDENT_TEST_SET`) ya fueron examinados durante el desarrollo, se reportan explícitamente como **Benchmark Externo de Sanidad (`external_sanity_benchmark_post_inspection`)** y no como una evaluación ciega definitiva:

* **Concordancia entre el checkpoint de validación (`112` ejemplos, $V=1,098$) y el refit de producción (`140` ejemplos, $V=1,284$):**
  * **Checkpoint de Validación (Fase 1, Época 16):** Exactitud = **95.83%**, Precisión = **92.31%**, Recall = **100.00%**, **F1 = 96.00%** ($TP=12, FP=1, FN=0, TN=11$), Exactitud `project_head` = **91.67%**.
  * **Checkpoint Final de Producción (Fase 2, Refit 140/140, 16 épocas):** Exactitud = **95.83%**, Precisión = **92.31%**, Recall = **100.00%**, **F1 = 96.00%** ($TP=12, FP=1, FN=0, TN=11$), Exactitud `project_head` = **95.83%**.
  * *Explicación técnica de la desaparición del antiguo FN:* Como explicación técnica plausible de la diferencia observada respecto a la corrida histórica (aunque no es una causalidad reproducida al haberse sobrescrito aquel checkpoint), al corregir la fuga de vocabulario en la Fase 1 (`V: 1284 -> 1098`), se modificaron las dimensiones de `nn.Embedding` y la época seleccionada (`14 -> 16`), elevándose el recall de validación (`92.86% -> 100.00%`) y superando `0.50` sobre la oración en Rust. En el estado actual reproducible, ambos checkpoints coinciden exactamente en saliencia (`F1 = 96.00%`, 1 único FP en *"Práctica de laboratorio número seis..."*: `prob = 0.9614` en producción / `0.9805` en validación).
* **Evaluación Controlada de MMR ($\lambda = 0.72$, `jaccard_cutoff = 0.52`) en 6 READMEs sintéticos** (vs. baseline `greedy` con los mismos filtros `salience >= 0.48` y `max_chars = 330`):
  * **Resultado principal en reducción de redundancia (4/6 casos con pares de oraciones):** En los cuatro repositorios donde MMR conservó dos oraciones complementarias (`rag-assistant`: `0.8333 -> 0.0000`, `iot-telemetry`: `0.5882 -> 0.0400`, `school-maui`: `0.5714 -> 0.0000`, `telemed-webrtc`: `0.8000 -> 0.0000`; `mmr_selected_count = 2`), **la similitud Jaccard media pasó de `0.6982` a `0.0100`** (`0.04 / 4`).
  * **Supresión de duplicados sin segunda oración seleccionable (2/6 casos restantes):** En `ecommerce-api` (`greedy = 0.8000` con 2 oraciones) y `cyber-ids` (`greedy = 0.6000` con 2 oraciones), tras suprimir la oración duplicada (`Jaccard > 0.52`), ninguna otra candidata alcanzó `salience_threshold = 0.48`, concluyendo ambos resúmenes con **1 oración** (`mmr_selected_count = 1`) al no existir un segundo elemento con el cual formar un par. *(Dato operacional complementario en el reporte JSON: al codificar dichos casos de una oración con `0.0`, el promedio aritmético sobre los 6 casos es `0.0067` frente a `0.6988` en `greedy`).*
  * Estos resultados corresponden a **6 escenarios sintéticos controlados** y no constituyen una garantía generalizada sin evaluación en un corpus amplio de READMEs reales.
* **Justificación del umbral `jaccard_cutoff = 0.52`:** Para descartar dos oraciones con $\sim 10$ tokens significativos se requiere que compartan $\ge 7$ de esos tokens ($\frac{7}{13} = 0.538 > 0.52$), mientras oraciones complementarias del mismo stack que solo comparten tecnologías (`FastAPI`, `Docker`, `PostgreSQL`) suelen ubicarse en $\text{Jaccard} \in [0.15, 0.29]$.
* **Chequeo de Anisotropía en el Espacio Latente (276 pares, 64-d):** Similitud coseno $L_2$-normalizada en `context_vecs`: $\min = -0.3539$, $\text{media} = 0.4318$, $\max = 0.9032$, $\sigma = 0.2514$.
* **Análisis de Errores Fuera de Muestra (`StratifiedGroupKFold`, 89 grupos, 140 predicciones OOS):** **16 errores** (**12 falsos positivos** y **4 falsos negativos**):
  * `oracion_introductoria_escolar_sin_patron_boilerplate` (**8 FP**): avisos académicos o skeletons en `pos_idx = 0` sin patrón explícito (ej. *"Tercera tarea de algoritmos..."*, *"Práctica 4 del laboratorio..."*, *"Carpeta de tareas semanales..."*).
  * `ruido_administrativo_con_vocabulario_tecnico` (**4 FP**): líneas de configuración o recursos con vocabulario técnico (`Copy .env.example...`, `Next.js...`, `port three thousand...`, `BlockchainFont...woff2`).
  * `alta_tasa_oov_sin_keywords` (**3 FN**) y `oracion_secundaria_con_bajo_traslape_de_stack` (**1 FN**).

---

## 7. Mejoras Implementadas para el Portafolio (`PortfolioReadmeNet` v2)

### 7.1 Interpretabilidad Basada en Atención Neuronal ($\alpha_t$)
- **Nota Metodológica sobre Atención vs. Explicabilidad Causal:**  
  Siguiendo la literatura de interpretabilidad en NLP (*Jain & Wallace, 2019*), la capa `SelfAttentionPooling` expone exactamente **qué palabras ponderó el codificador BiLSTM** para resumir la secuencia textual en el vector contextual $c \in \mathbb{R}^{64}$; sin embargo, dado que la clasificación final combina dicha rama con 6 características estructurales dentro de `shared_fusion`, los pesos $\alpha_t$ se presentan honestamente en el sistema como **mecanismo de interpretabilidad de atención léxica ($\alpha_t$)** y no como una demostración causal absoluta de toda la red.
- **Backend ([`network.py`](file:///c:/Users/danie/Desktop/tareas/uabc/7semestre/proyec/portafolioDinamico/backend/ml/network.py) y [`predictor.py`](file:///c:/Users/danie/Desktop/tareas/uabc/7semestre/proyec/portafolioDinamico/backend/ml/predictor.py)):**  
  `forward_with_context()` expone los pesos $\alpha_t$ y el vector `text_vec` de 64 dimensiones. `_extract_attention_tokens()` emplea `tokenize_surface_text()` para extraer hasta 8 tokens superficiales legibles normalizados respecto al máximo para poblar `palabras_atencion` y `metricas_xai` en `detalle_tecnico` ([`repo_inspector.py`](file:///c:/Users/danie/Desktop/tareas/uabc/7semestre/proyec/portafolioDinamico/backend/repo_inspector.py#L976-L999)).
- **Frontend ([`index.html`](file:///c:/Users/danie/Desktop/tareas/uabc/7semestre/proyec/portafolioDinamico/index.html#L155-L174), [`app.js`](file:///c:/Users/danie/Desktop/tareas/uabc/7semestre/proyec/portafolioDinamico/src/js/app.js), [`styles.css`](file:///c:/Users/danie/Desktop/tareas/uabc/7semestre/proyec/portafolioDinamico/src/css/styles.css)):**  
  En Pantalla 2 se integró el botón bilingüe **«✨ Interpretabilidad: Atención ($\alpha_t$)»** / **«✨ Interpretability: Attention ($\alpha_t$)»** que muestra telemetría, barras de importancia proporcional y resaltado seguro en DOM (`<mark class="xai-highlight">`).

### 7.2 Diversidad Semántica mediante Maximal Marginal Relevance (MMR)
- **Implementación en `_compute_hybrid_similarity()` y `_pick_next_mmr_candidate()`:**  
  Para la segunda oración del resumen y hasta 5 `puntos_clave`, maximiza:
  $$\text{MMR}(s_i) = \lambda \cdot \text{Score}(s_i) - (1 - \lambda) \cdot \max_{s_j \in S} \text{Sim}_{\text{híbrida}}(s_i, s_j), \quad \lambda = 0.72$$
  Usando similitud coseno normalizada $L_2$ vía `F.cosine_similarity` sobre vectores de 64 dimensiones combinada con similitud léxica de Jaccard ($\text{sim}_{\text{híbrida}} = 0.5 \max(0, \cos) + 0.5 \cdot \text{Jaccard}$), aplicando corte estricto de duplicidad cuando $\text{Jaccard} > 0.52$.

---

## 8. Limitaciones Vigentes Tras Auditoría Experimental

1. **Sesgo posicional del corpus (`pos_idx == 0`):** En `dataset_readmes.json`, **57 de 70 oraciones positivas (`81.4%`)** aparecen en la posición inicial (`pos_idx == 0`), frente a **23 de 70 negativas (`32.9%`)**. Esto explica por qué la rama estructural sola alcanza `85.71%` de F1 y constituye la principal prioridad de balanceo para futuras ampliaciones de datos.
2. **Procedencia inferida en 26 grupos mixtos:** De los 89 grupos `repo_id`, 16 tienen procedencia comprobada del mismo documento o plantilla oficial y 47 son unitarios, mientras 26 grupos mixtos provienen de emparejamiento compatible por stack/longitud; ampliar el corpus con READMEs reales completos de múltiples secciones por proyecto eliminará esta limitación.
3. **Evaluación MMR limitada a 6 READMEs sintéticos y ausencia de Hold-Out ciego final:** Tanto la calibración de `jaccard_cutoff = 0.52` sobre READMEs reales diversos como un nuevo conjunto externo totalmente ciego quedan pendientes para una siguiente fase de datos.
4. **Tasa de tokens fuera de vocabulario en dominios inéditos ($V = 1,098$ en validación / $1,284$ en producción):** 3 de los 4 falsos negativos en `StratifiedGroupKFold` ocurrieron con $35\%–73\%$ de tokens `<UNK>`.
5. **Dependencia de PyTorch en Runtime (~200–300 MB):** Aunque la inferencia tarda milisegundos en CPU, empaquetar `torch` completo aumenta el tamaño del contenedor.

---

## 9. Roadmap Guardado para Siguiente Fase

1. **Recolección de READMEs reales multi-oración + nuevo Hold-Out ciego:** Reemplazar los 26 emparejamientos por compatibilidad con ejemplos reales extraídos de repositorios verificables, balancear `pos_idx >= 1`, construir un nuevo benchmark ciego nunca inspeccionado durante ajustes, y medir MMR en decenas de READMEs reales.
2. **Representaciones subpalabra ligeras (FastText / Char-n-gram o BPE):** Sustituir el stemming descartado en el Experimento 2 para reducir OOV sin destruir contraste morfológico.
3. **Cuantización Dinámica en CPU y Exportación a ONNX Runtime (Mejora 4):** Reducir la huella de memoria/disco en producción (`INT8` con `torch.ao.quantization.quantize_dynamic` o `onnxruntime.InferenceSession` manteniendo salidas `["salience_logits", "project_logits", "attn_weights", "text_vec"]`).

---

## 10. Resumen Ejecutivo para Defensa / Portafolio

> *"Desarrollé un sistema de Portafolio Dinámico impulsado por una red neuronal propia en PyTorch (`PortfolioReadmeNet`: BiLSTM + Self-Attention Pooling + rama estructural multimodal de 6 variables). El entrenamiento sigue un protocolo en dos fases (`train.py`): la Fase 1 valida sin fuga de vocabulario (`112/28`, $V=1,098$, Época 16: `F1 = 93.33%`, `val_loss = 0.3429`), y la Fase 2 reentrena el modelo final de producción sobre los 140 registros con hiperparámetros y épocas congeladas ($V=1,284$). En validación cruzada `StratifiedGroupKFold` sobre 89 grupos (30 mixtos = 4 de procedencia comprobada + 26 emparejados por compatibilidad de stack, con `group_overlap = 0`) alcanzó `F1 = 89.28% ± 6.56%` (`ddof=1`). Sobre 5 semillas, `SelfAttentionPooling` (`90.53% ± 4.76%`) se conserva como decisión de diseño para interpretabilidad léxica ($\alpha_t$) frente a `Mean Pooling` (`90.61% ± 5.66%`, sin ventaja predictiva concluyente). También documenté el rechazo (*No-Go*) del stemming agresivo, limpié `BOILERPLATE_PATTERNS` de reglas derivadas de inspección externa (obteniendo `96.00%` en ambos checkpoints sobre el Benchmark Externo de Sanidad $N=24$) y evalué MMR (`jaccard_cutoff = 0.52`) en 6 READMEs sintéticos: en los 4 casos donde MMR conservó dos oraciones complementarias, la similitud Jaccard media cayó de `0.6982` a `0.0100`, mientras en los otros 2 casos se suprimió el duplicado sin segunda oración seleccionable (promedio operacional complementario de `0.0067` sobre 6)."*
