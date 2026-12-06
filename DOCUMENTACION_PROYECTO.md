# Documentación Detallada del Proyecto: Gestor de Pedidos con Deep Learning

Sistema de Procesamiento de Lenguaje Natural (NLP) y Aprendizaje Profundo (*Deep Learning*) que transforma mensajes de clientes de restaurante escritos en lenguaje natural (con saludos, modismos, indecisiones o cambios) en órdenes claras y estructuradas.

El proyecto integra **3 arquitecturas de redes neuronales** independientes dentro de una misma interfaz web con 4 pestañas principales (**1. Bi-GRU**, **2. Text-CNN**, **3. LSTM** y **4. Comparativa**).

---

## 1. Los 3 Modelos Implementados

Todos los modelos utilizan **redes neuronales profundas entrenadas desde cero** sobre el mismo conjunto de datos en español (`data/dataset/train.json`, `val.json` y `test.json`).

### 1.1. Modelo 1: Bi-GRU (+ Linear-Chain CRF)
Es el pipeline integral de 3 etapas diseñado en **PyTorch**:
* **Etapa 1 — Clasificación de Intención (`BiGRUIntentClassifier`):**
  * **Qué hace:** determina qué quiere el cliente entre 4 categorías: `pedido`, `consulta`, `reclamo` o `saludo_otro`.
  * **Cómo funciona:** convierte cada palabra en un vector (*Embedding* de 128 dimensiones), lo pasa por una **Bi-GRU de 2 capas** (lee la oración de izquierda a derecha y de derecha a izquierda para captar contexto completo), aplica **Masked Mean-Pooling** (promedia solo palabras reales ignorando relleno `<PAD>`) y una capa densa (`MLP`) con `ReLU` y `Dropout(0.3)` produce los puntajes de las 4 clases.
* **Etapa 2 — Extracción de Entidades NER (`BiGRUNERTagger`):**
  * **Qué hace:** solo si el mensaje es `pedido`, etiqueta cada palabra con una de **18 etiquetas BIO** (`PRODUCTO`, `CANTIDAD`, `UNIDAD`, `INGREDIENTE`, `MODIFICACION`, `NEGACION`, `EXCLUSION`, `SUST_DE`, `SUST_A` y `O`).
  * **Cómo funciona:** usa otro `Embedding(128)` + `Bi-GRU` de 2 capas + capa lineal de emisiones + una capa **Linear-Chain CRF** que aprende qué transiciones entre etiquetas son válidas (por ejemplo, `I-PRODUCTO` solo puede seguir a `B-PRODUCTO`) y elige la secuencia óptima global mediante el **algoritmo de Viterbi**.
* **Etapa 3 — Estructuración (Reglas + Ontología):**
  * Vincula cantidades, exclusiones y sustituciones a su producto correspondiente, normaliza sinónimos contra `data/menu_ontology.json` y genera el **Contrato JSON** y la **orden resumida**.

### 1.2. Modelo 2: Text-CNN
Es un reconocedor especializado en productos implementado en **PyTorch**:
* **Qué hace:** localiza una o varias menciones de productos del menú dentro de un mensaje y las normaliza a su nombre canónico (por ejemplo, `"papitas"` → `"Papas Fritas"`).
* **Cómo funciona:** utiliza un `Embedding(128)` seguido de **3 capas convolucionales 1D paralelas** (`Conv1d`) con **100 filtros cada una** y tamaños de ventana (*kernel*) **3, 4 y 5 palabras**, con relleno (*padding*) para conservar la posición de cada token. Concatena las 3 ramas (`300` características por token), aplica `ReLU`, `Dropout(0.3)` y una capa lineal que predice una de 3 etiquetas BIO por palabra: `O`, `B-PRODUCTO` o `I-PRODUCTO`.
* **Diferencia clave:** no usa *global max-pooling* porque necesita conservar la posición exacta de cada palabra para recortar las menciones.

### 1.3. Modelo 3: LSTM (Encoder-Decoder con Atención)
Es un traductor secuencia a secuencia (*Seq2Seq*) implementado en **TensorFlow / Keras**:
* **Qué hace:** lee el mensaje libre completo del cliente y genera directamente el texto de la orden resumida (por ejemplo: `"2x hamburguesa doble sin cebolla, 1x papas fritas"` o `"[consulta]"`).
* **Cómo funciona:**
  * **Encoder:** `Embedding(96)` → `LSTM(128)` que procesa el mensaje de entrada (hasta 51 tokens) y produce estados ocultos `[h, c]` más las salidas secuenciales.
  * **Atención (`Attention`):** permite al decodificador enfocarse en las palabras más relevantes del mensaje original mientras genera cada palabra de la orden.
  * **Decoder:** `Embedding(96)` → `LSTM(128)` inicializada con `[h, c]`, concatenada con el vector de contexto de Atención → capa `Dense` con `softmax` que predice palabra por palabra desde `inicio` hasta `fin`.
  * Durante el entrenamiento utiliza **Teacher Forcing** (alimenta la palabra real anterior para acelerar el aprendizaje) excluyendo el relleno (`padding`) de la pérdida y exactitud.

---

## 2. Dónde Está Cada Modelo en el Código

| Modelo | Archivo | Clase / Función Principal | Qué hace |
| :--- | :--- | :--- | :--- |
| **Bi-GRU (Intención)** | `src/models/intent_classifier.py` | `BiGRUIntentClassifier` | Red neuronal Bi-GRU (2 capas) + Masked Mean-Pooling + MLP. |
| **Bi-GRU (NER + CRF)** | `src/models/ner_tagger.py` | `BiGRUNERTagger`, `LinearChainCRF` | Red Bi-GRU + CRF nativo en PyTorch + decodificador Viterbi. |
| **Bi-GRU (Relaciones y JSON)** | `src/models/relation_extractor.py`, `src/structuring/parser.py` | `OrderRelationExtractor`, `OrderParser` | Asocia atributos a productos, normaliza con la ontología y arma el JSON/orden. |
| **Bi-GRU (Pipeline y Entreno)** | `src/pipeline.py`, `src/train_intent.py`, `src/train_ner.py`, `src/evaluate.py` | `OrderExtractionPipeline` | Orquesta todo el flujo, entrena y evalúa sobre `test.json`. |
| **Text-CNN (Arquitectura)** | `cnn/modelo_cnn.py` | `ReconocedorProductosCNN`, `normalizar_mencion_producto` | Red Conv1D paralela (k=3, 4, 5) y normalizador de alias coloquiales. |
| **Text-CNN (Entreno y Predicción)** | `cnn/entrenar_cnn.py`, `cnn/prediccion_cnn.py` | `entrenar`, `IdentificadorProductosCNN` | Entrena el detector BIO de productos y ejecuta predicciones. |
| **LSTM (Entreno y Arquitectura)** | `lstm/entrenar_lstm.py` | `construir_modelo`, `exactitud_comandas` | Construye el Encoder-Decoder LSTM + Atención en Keras y entrena. |
| **LSTM (Predicción)** | `lstm/prediccion_lstm.py` | `cargar_recursos_lstm`, `decodificar_lote`, `predecir` | Carga `modelo_lstm.keras` y decodifica paso a paso la orden. |
| **Preprocesamiento Compartido** | `src/preprocessing/tokenizer.py`, `src/preprocessing/vocabulary.py` | `SimpleSpanishTokenizer`, `Vocabulary`, `TagVocabulary` | Normalización Unicode NFC, tokenización en español y mapeo a IDs. |
| **Interfaz Web Multi-Modelo** | `src/main.py`, `src/web_ui.py`, `src/ui/index.html` | `MultiModelService`, `launch_web_ui` | Servidor HTTP, API REST (`/api/status`, `/api/predict`, `/api/evaluate`, `/api/train/*`) e interfaz gráfica con las 4 pestañas. |

---

## 3. Estructura de Carpetas

```text
Machine Proyecto 2/
├── src/                               # Pipeline Bi-GRU + CRF e Interfaz Web
│   ├── main.py                        # Punto de entrada principal (abre la Web UI o consola)
│   ├── web_ui.py                      # Servidor HTTP multi-modelo (Bi-GRU, Text-CNN, LSTM)
│   ├── ui/
│   │   └── index.html                 # Interfaz web (4 pestañas, grafos SVG y gráficas)
│   ├── pipeline.py                    # Orquestador End-to-End de Bi-GRU + CRF
│   ├── train_intent.py                # Entrenamiento Etapa 1 (Intención)
│   ├── train_ner.py                   # Entrenamiento Etapa 2 (NER + CRF)
│   ├── evaluate.py                    # Evaluación por consola sobre test.json
│   ├── models/
│   │   ├── intent_classifier.py       # Red Bi-GRU de Intención
│   │   ├── ner_tagger.py              # Red Bi-GRU + Linear-Chain CRF
│   │   └── relation_extractor.py      # Vinculación de entidades a cada producto
│   ├── preprocessing/
│   │   ├── tokenizer.py               # Tokenizador en español con offsets
│   │   └── vocabulary.py              # Vocabularios de tokens y etiquetas BIO
│   └── structuring/
│       └── parser.py                  # Normalización contra menú y formato JSON/orden
├── cnn/                               # Modelo 2: Text-CNN (PyTorch)
│   ├── modelo_cnn.py                  # Arquitectura Conv1D (k=3, 4, 5)
│   ├── entrenar_cnn.py                # Script de entrenamiento de productos
│   ├── prediccion_cnn.py              # Inferencia y normalización de productos
│   ├── LEAME.md                       # Guía específica de la CNN
│   └── salidas_productos/             # Pesos entrenados, vocabulario, métricas y gráficas CNN
├── lstm/                              # Modelo 3: LSTM + Atención (TensorFlow/Keras)
│   ├── entrenar_lstm.py               # Entrenamiento Encoder-Decoder con Atención
│   ├── prediccion_lstm.py             # Decodificación autorregresiva de órdenes
│   ├── requirements.txt               # Dependencias específicas de TensorFlow
│   ├── README.md                      # Guía específica del LSTM
│   └── salidas/                       # modelo_lstm.keras, tokenizadores, metadata e historial
├── data/                              # Ontología y datasets compartidos
│   ├── menu_ontology.json             # 13 productos del menú, sinónimos, ingredientes y marcadores
│   ├── clean_datasets.py              # Limpieza del lote base
│   ├── expand_gold_examples.py        # Generación de ejemplos reales ampliados (indecisiones, cancelaciones, agregados)
│   ├── generator.py                   # Generador de splits train/val/test
│   └── dataset/                       # train.json (1,849), val.json (387), test.json (389), gold_*.json
├── models_saved/                      # Artefactos entrenados de Bi-GRU + CRF
│   ├── intent_model.pt                # Pesos Bi-GRU Intención
│   ├── ner_model.pt                   # Pesos Bi-GRU + CRF NER
│   ├── vocab.json / tag_vocab.json    # Vocabularios aprendidos (568 tokens, 18 tags BIO)
│   ├── intent_map.json                # Mapeo de las 4 intenciones
│   ├── eval_metrics.json              # Caché de evaluación en test.json
│   └── train_history.json             # Historial de curvas de entrenamiento
├── demo.py                            # Demo interactiva alternativa por consola
├── requirements.txt                   # Dependencias principales del proyecto
└── DOCUMENTACION_PROYECTO.md          # Este documento
```

---

## 4. Dependencias Utilizadas y Para Qué Sirve Cada Una

### Dependencias principales (`requirements.txt`)
* **`torch` (PyTorch):** motor de *Deep Learning* usado para construir, entrenar (backpropagation + optimizador Adam) y ejecutar **Bi-GRU + CRF** y **Text-CNN**.
* **`scikit-learn`:** cálculo de matrices de confusión, exactitud, precisión, sensibilidad y reportes de clasificación.
* **`seqeval`:** librería especializada en NLP para evaluar etiquetado secuencial BIO (*F1 estricto* por entidad/mención completa, no solo por palabra aislada).
* **`numpy`:** operaciones matemáticas con arreglos y tensores numéricos.
* **`pandas`:** carga y limpieza de archivos CSV iniciales (`dataset_pedidos_lote1.csv`, `recetas.csv`).
* **`matplotlib` / `seaborn`:** generación de gráficas estáticas (como `graficas_cnn.png`) y soporte para análisis exploratorio.
* **`tqdm`:** barras de progreso en consola para scripts de procesamiento/entrenamiento.
* **`jupyter`:** soporte para notebooks de experimentación.

### Dependencias del módulo LSTM (`lstm/requirements.txt`)
* **`tensorflow` (incluye Keras):** motor de *Deep Learning* utilizado para definir, entrenar y cargar el modelo **LSTM Encoder-Decoder con Atención** (`modelo_lstm.keras`) y sus tokenizadores.

### Librería estándar de Python (sin instalación adicional)
* **`http.server`, `threading`, `json`, `urllib`, `subprocess`, `webbrowser`:** alimentan la interfaz web local (`src/web_ui.py`), permiten entrenar en segundo plano sin congelar la app y renderizan todas las gráficas SVG 100% sin depender de librerías externas de frontend.

---

## 5. Las Métricas y Qué Representa Cada Símbolo

### 5.1. Símbolos fundamentales de clasificación
A partir de la **Matriz de Confusión**, para cada clase (en esquema *One-vs-Rest*, es decir, *"esta clase vs. todas las demás"*) se cuentan cuatro valores:

* **$TP$ (*True Positives* / Verdaderos Positivos):** mensajes que **sí** pertenecían a la clase y el modelo los predijo **correctamente** en esa clase.
* **$TN$ (*True Negatives* / Verdaderos Negativos):** mensajes que **no** pertenecían a la clase y el modelo **acertó** al no asignarlos a ella.
* **$FP$ (*False Positives* / Falsos Positivos):** falsa alarma — el modelo dijo que pertenecía a la clase, pero en realidad **no** era así.
* **$FN$ (*False Negatives* / Falsos Negativos):** omisión — el mensaje **sí** pertenecía a la clase, pero el modelo no lo detectó.
* **$P = TP + FN$:** total real de casos positivos de esa clase (*Soporte*).
* **$N = TN + FP$:** total real de casos negativos (todas las demás clases).

### 5.2. Las 7 métricas de evaluación de clasificación

1. **Exactitud y tasa de reconocimiento (*Accuracy*):**
   $$\text{Exactitud} = \frac{TP + TN}{P + N}$$
   Proporción total de predicciones correctas sobre todos los mensajes evaluados.

2. **Tasa de error y clasificación errónea (*Error Rate*):**
   $$\text{Tasa de error} = \frac{FP + FN}{P + N} = 1 - \text{Exactitud}$$
   Proporción de mensajes en los que el modelo se equivocó. Mientras más baja (cercana a 0%), mejor.

3. **Sensibilidad, tasa positiva real o *Recall* ($TPR$):**
   $$\text{Sensibilidad} = \frac{TP}{P} = \frac{TP}{TP + FN}$$
   De todos los casos que **realmente** eran de una clase (ej. todos los pedidos reales), qué porcentaje logró detectar el modelo. Penaliza los **falsos negativos** (pedidos que se pierden).

4. **Especificidad o tasa negativa real ($TNR$):**
   $$\text{Especificidad} = \frac{TN}{N} = \frac{TN}{TN + FP}$$
   De todos los mensajes que **no** eran de esa clase, qué porcentaje descartó correctamente el modelo. Penaliza las **falsas alarmas** ($FP$).

5. **Precisión (*Precision*):**
   $$\text{Precisión} = \frac{TP}{TP + FP}$$
   Cuando el modelo predice una clase, qué porcentaje de veces tiene razón. Alta precisión significa pocas falsas alarmas.

6. **Puntaje $F_1$:**
   $$F_1 = \frac{2 \times \text{Precisión} \times \text{Sensibilidad}}{\text{Precisión} + \text{Sensibilidad}}$$
   Media armónica entre Precisión y Sensibilidad. Solo es alta si **ambas** son altas; es la métrica estándar cuando hay desbalance de clases.

7. **Puntaje $F_\beta$ (con $\beta \ge 0$):**
   $$F_\beta = \frac{(1 + \beta^2) \times \text{Precisión} \times \text{Sensibilidad}}{\beta^2 \times \text{Precisión} + \text{Sensibilidad}}$$
   Generalización de $F_1$ donde el símbolo **$\beta$ (Beta)** es un número real no negativo que controla cuánto peso se le da a la **Sensibilidad** frente a la **Precisión**:
   * **$\beta = 1$:** equivale exactamente a $F_1$ (equilibrio 50/50 entre Precisión y Sensibilidad).
   * **$\beta < 1$ (ej. $\beta = 0.5$):** da **más importancia a la Precisión** (útil cuando quieres evitar falsas alarmas, como crear un pedido cuando el cliente solo saludaba).
   * **$\beta > 1$ (ej. $\beta = 2.0$):** da **más importancia a la Sensibilidad** (útil cuando es más grave perder un pedido o una exclusión por alergia que generar una alerta extra).

### 5.3. Otros símbolos y términos usados en la aplicación
* **Macro Avg (Promedio Macro):** promedia la métrica dando el **mismo peso** a cada clase sin importar cuántos ejemplos tenga (evita que una clase mayoritaria oculte errores en clases pequeñas).
* **Etiquetas BIO (`B-`, `I-`, `O`):**
  * `B-` (*Begin*): inicio de una entidad (ej. `B-PRODUCTO` en *"hamburguesa"*).
  * `I-` (*Inside*): continuación de la misma entidad (ej. `I-PRODUCTO` en *"doble"*).
  * `O` (*Outside*): palabra que no forma parte de ninguna entidad (ej. *"hola"*, *"por favor"*).
* **`<PAD>` y `<UNK>`:** `<PAD>` es relleno para igualar longitudes de frases en un lote; `<UNK>` representa palabras desconocidas fuera del vocabulario.
* **Época (*Epoch*):** una pasada completa de la red neuronal por todo el conjunto de entrenamiento (`train.json`).
* **Batch Size (Tamaño de lote):** cantidad de mensajes procesados juntos antes de actualizar los pesos de la red.
* **Learning Rate ($lr$):** tamaño del paso de ajuste del optimizador **Adam** en cada actualización.
* **Pérdida ($\mathcal{L}$ / *Loss*):** número que mide cuánto se equivocó el modelo (`Cross-Entropy` o `CRF Negative Log-Likelihood`). Durante el entrenamiento debe **bajar**.
* **Exact Match (JSON / Orden):** porcentaje de pedidos donde la salida completa coincide exactamente con la referencia esperada.
* **Reducción de lectura:** porcentaje de caracteres eliminados entre el mensaje original del cliente y la orden resumida.
* **Latencia (ms/msg):** tiempo promedio en milisegundos que tarda el modelo en procesar un mensaje.

---

## 6. Las Gráficas y Qué Representan

### 6.1. Subpestaña *Dataset y Modelo*
1. **Gráfica Donut (Composición del Dataset):** muestra el porcentaje y conteo de **ejemplos reales (Gold)** frente a **ejemplos sintéticos** en el conjunto total (`2,625` mensajes entre `train`, `val` y `test`).
2. **Barras Agrupadas — Intenciones por Split:** compara cuántos ejemplos de `pedido`, `consulta`, `reclamo` y `saludo_otro` hay en `train`, `val` y `test`. Permite detectar visualmente desbalance de clases.
3. **Barras Horizontales — Entidades BIO en Entrenamiento:** muestra la frecuencia de cada entidad (`CANTIDAD`, `PRODUCTO`, `EXCLUSION`, `NEGACION`, `MODIFICACION`, `INGREDIENTE`, `UNIDAD`, `SUST_A`, `SUST_DE`), dejando ver cuáles son más abundantes y cuáles más escasas.
4. **Barra Proporcional — Exactitud vs. Tasa de Error:** barra dividida al 100% (verde = aciertos, rojo = errores) para dimensionar visualmente el margen de error global.
5. **Barras Agrupadas por Clase (5 barras por clase):** muestra lado a lado **Sensibilidad**, **Especificidad**, **Precisión**, **$F_1$** y **$F_\beta$** para cada clase, actualizándose en vivo al mover el selector de $\beta$.
6. **Mapa de Calor — Matriz de Confusión:** tabla donde las filas son la clase **Real** y las columnas la clase **Predicha**.
   * La **diagonal principal (verde)** concentra los aciertos ($TP$).
   * Las celdas **fuera de la diagonal (rojo)** revelan exactamente qué clases se están confundiendo entre sí.

### 6.2. Subpestaña *Entrenamiento*
1. **Grafo de la Red Neuronal (SVG):** representa las neuronas como **nodos circulares** agrupados por capas, las **aristas grises** como conexiones sinápticas del *Forward Pass* (de entrada a salida) y las **flechas rojas discontinuas inferiores** como la **Backpropagation** (el optimizador Adam ajustando los pesos hacia atrás). Cada modelo dibuja su propia arquitectura real (Bi-GRU, Conv1D paralelas o Encoder-Decoder LSTM + Atención).
2. **Curva de Pérdida (*Loss* por Época):** línea que muestra cómo disminuye el error de entrenamiento (y validación en LSTM) época tras época. Si la curva baja suavemente y se estabiliza, el modelo está aprendiendo correctamente.
3. **Curva de Validación (*Val F1 / Accuracy* por Época):** muestra la calidad real en datos no vistos durante el entrenamiento (`val.json`). El punto destacado (`★`) señala la época donde se guardó el mejor checkpoint.

### 6.3. Pestaña *4. Comparativa* (los 3 modelos juntos)
1. **Tarjetas de Líderes (KPIs):** resumen instantáneo del modelo ganador en Exactitud, Sensibilidad, Especificidad y $F_1$-Macro.
2. **Gráfica de Barras Agrupadas (3 colores):** coloca juntos **Bi-GRU** (terracota), **Text-CNN** (verde albahaca) y **LSTM** (azul pizarra) en las 7 métricas simultáneamente para comparar fortalezas y debilidades directas.
3. **Gráfica Radar / Telaraña (6 ejes):** dibuja un polígono por cada modelo sobre los 6 ejes positivos (`Exactitud`, `Sensibilidad`, `Especificidad`, `Precisión`, `F1`, `Fβ`). **Cuanto más grande y equilibrado sea el polígono hacia el borde exterior, mejor y más balanceado es el modelo.**
4. **Tabla Comparativa Detallada:** reúne todas las métricas numéricas, *Exact Match*, latencia, vocabulario y alcance de cada arquitectura, resaltando en verde el mejor valor de cada fila para facilitar la explicación en la presentación.
