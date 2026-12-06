# Gestor de Pedidos · Sistema NLP Multi-Modelo con Deep Learning

Sistema de Procesamiento de Lenguaje Natural (NLP) y Aprendizaje Profundo entrenado **desde cero (*From Scratch*)** que analiza mensajes de clientes de restaurante escritos en lenguaje natural (con cortesías, modismos, indecisiones, cancelaciones o agregados tardíos) y los convierte en **órdenes claras** y **contratos JSON estructurados**.

Incluye una **interfaz web interactiva** que integra y compara **3 arquitecturas de redes neuronales**:
1. **Bi-GRU (+ Linear-Chain CRF)** — Clasificación de intención (4 clases) + Extracción de entidades BIO (18 etiquetas) + Estructuración contra ontología (*PyTorch*).
2. **Text-CNN** — Reconocimiento y normalización de productos del menú mediante convoluciones 1D paralelas (*PyTorch*).
3. **LSTM (Encoder-Decoder con Atención)** — Traducción secuencia a secuencia (*Seq2Seq*) que convierte directamente el mensaje en la orden resumida (*TensorFlow / Keras*).

> Para la explicación detallada de las arquitecturas, fórmulas matemáticas, métricas ($TP, TN, FP, FN, F_\beta, \beta$, etc.) y gráficas, consulta [DOCUMENTACION_PROYECTO.md](DOCUMENTACION_PROYECTO.md).

---

## 1. Interfaz Web (4 Pestañas)

Al ejecutar `python src/main.py` se abre la interfaz web en `http://127.0.0.1:8000` con:
* **1. Bi-GRU**, **2. Text-CNN** y **3. LSTM**, cada una con 3 subpestañas:
  * **Analizador:** pruebas en vivo, historial por modelo, cinta de tokens/BIO, orden sintetizada y JSON copiable.
  * **Dataset y Modelo:** estadísticas del dataset, gráficas de composición/intenciones/entidades y evaluación en `test.json` con las **7 métricas de clasificación** (Exactitud, Tasa de error, Sensibilidad, Especificidad, Precisión, $F_1$, $F_\beta$ con $\beta$ interactivo) y **Matriz de Confusión**.
  * **Entrenamiento:** botón **Entrenar** en segundo plano, **grafo de red neuronal en SVG** específico de cada modelo (con *Forward Pass* y *Backpropagation*), curvas de pérdida/validación en tiempo real y registro de épocas.
* **4. Comparativa:** compara los 3 modelos lado a lado con tarjetas de líderes, barras agrupadas, gráfica radar y tabla detallada.

---

## 2. Estructura del Repositorio

```text
Machine Proyecto 2/
├── src/                               # Pipeline Bi-GRU + CRF e Interfaz Web
│   ├── main.py                        # Punto de entrada principal (Web UI o consola)
│   ├── web_ui.py                      # Servidor HTTP multi-modelo (Bi-GRU, Text-CNN, LSTM)
│   ├── ui/
│   │   └── index.html                 # Interfaz web (4 pestañas, grafos SVG y gráficas)
│   ├── pipeline.py                    # Orquestador End-to-End de Bi-GRU + CRF
│   ├── train_intent.py                # Entrenamiento Etapa 1 (Bi-GRU Intención)
│   ├── train_ner.py                   # Entrenamiento Etapa 2 (Bi-GRU + CRF NER)
│   ├── evaluate.py                    # Evaluación por consola sobre test.json
│   ├── models/
│   │   ├── intent_classifier.py       # Red Bi-GRU de Intención
│   │   ├── ner_tagger.py              # Red Bi-GRU + Linear-Chain CRF + Viterbi
│   │   └── relation_extractor.py      # Vinculación de cantidades, exclusiones y sustituciones
│   ├── preprocessing/
│   │   ├── tokenizer.py               # Tokenizador en español con offsets
│   │   └── vocabulary.py              # Vocabularios de tokens y etiquetas BIO
│   └── structuring/
│       └── parser.py                  # Normalización contra ontología y formato JSON/orden
├── cnn/                               # Modelo 2: Text-CNN (PyTorch)
│   ├── modelo_cnn.py                  # Arquitectura Conv1D (k=3, 4, 5)
│   ├── entrenar_cnn.py                # Entrenamiento del reconocedor de productos
│   ├── prediccion_cnn.py              # Predicción y normalización de productos
│   └── salidas_productos/             # Pesos, vocabulario, métricas y gráficas CNN
├── lstm/                              # Modelo 3: LSTM + Atención (TensorFlow/Keras)
│   ├── entrenar_lstm.py               # Entrenamiento Seq2Seq Encoder-Decoder con Atención
│   ├── prediccion_lstm.py             # Decodificación autorregresiva de órdenes
│   ├── requirements.txt               # Dependencias de TensorFlow para LSTM
│   └── salidas/                       # modelo_lstm.keras, tokenizadores, metadata e historial
├── data/                              # Ontología y generación de datasets
│   ├── menu_ontology.json             # 13 productos del menú, sinónimos e ingredientes
│   ├── clean_datasets.py              # Limpieza del lote base
│   ├── expand_gold_examples.py        # Ampliación de ejemplos reales (indecisiones, cancelaciones, agregados)
│   ├── generator.py                   # Generación de splits balanceados sin fuga train->test
│   └── dataset/
│       ├── gold_seed_cleaned.json     # Benchmark real base
│       ├── gold_expanded.json         # Ejemplos reales ampliados (+87)
│       ├── train.json                 # 1,849 ejemplos (99 reales)
│       ├── val.json                   # 387 ejemplos (13 reales)
│       └── test.json                  # 389 ejemplos (15 reales)
├── models_saved/                      # Pesos, vocabularios e historial de Bi-GRU + CRF
├── demo.py                            # Demo interactiva en consola
├── requirements.txt                   # Dependencias principales (PyTorch, scikit-learn, seqeval, etc.)
├── DOCUMENTACION_PROYECTO.md          # Documentación técnica y matemática detallada
└── README.md
```

---

## 3. Guía de Instalación (Paso a Paso)

### Requisitos previos
* **Python 3.10 a 3.13** (recomendado Python 3.12 o 3.13).
* **Git** instalado.

### Paso 1: Clonar el repositorio y entrar a la carpeta
```powershell
git clone https://github.com/camilonogales96/MachineProyecto.git
cd MachineProyecto
```

### Paso 2: Crear y activar el entorno virtual (`.venv`)
En **Windows (PowerShell)**:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(Si PowerShell bloquea la activación por permisos, ejecuta una sola vez:)*
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
.\.venv\Scripts\Activate.ps1
```

En **Linux / macOS**:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Paso 3: Instalar dependencias
1. **Dependencias principales (Bi-GRU, Text-CNN, métricas y gráficas):**
   ```powershell
   pip install -r requirements.txt
   ```
2. **Dependencias del modelo LSTM (TensorFlow / Keras):**
   ```powershell
   pip install -r lstm\requirements.txt
   ```

---

## 4. Guía de Ejecución

### Abrir la Interfaz Web (recomendado)
```powershell
python src\main.py
```
Abrirá automáticamente el navegador en `http://127.0.0.1:8000` con los 3 modelos y la pestaña **4. Comparativa**.

Opciones adicionales de `src/main.py`:
```powershell
# Cambiar puerto o abrir sin lanzar navegador
python src\main.py --puerto 8080 --no-browser

# Modo consola interactiva (Bi-GRU)
python src\main.py --consola

# Inferencia rápida de un solo mensaje
python src\main.py --texto "Hola, quiero 2 hamburguesas dobles sin cebolla y unas papas"

# Evaluación completa de Bi-GRU por consola
python src\main.py --evaluar
```

### Regenerar datasets (opcional)
```powershell
python data\clean_datasets.py
python data\expand_gold_examples.py
python data\generator.py
```

### Entrenar cada modelo desde consola (también disponible desde la pestaña *Entrenamiento* en la Web UI)
```powershell
# 1. Bi-GRU (Intención + NER CRF)
python src\train_intent.py
python src\train_ner.py

# 2. Text-CNN (Reconocedor de productos)
python cnn\entrenar_cnn.py --epocas 12 --tamano-lote 32

# 3. LSTM (Encoder-Decoder con Atención)
python lstm\entrenar_lstm.py --epochs 40 --batch-size 32
```

### Uso programático del Pipeline Bi-GRU
```python
from src.pipeline import OrderExtractionPipeline

pipeline = OrderExtractionPipeline()
resultado = pipeline.process("Hola buenas tardes, quisiera 2 hamburguesas dobles sin cebolla y una porción de papas por favor")

print(resultado["comanda_cocina"])
# Salida: "2x Hamburguesa Doble sin cebolla, 1x Papas Fritas"

print(resultado["contrato_json"])
```
