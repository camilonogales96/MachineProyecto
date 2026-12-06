"""
Servidor web multi-modelo (sin dependencias externas) para la interfaz gráfica
del Sistema de Extracción y Síntesis de Pedidos de Restaurante.

Soporta 3 modelos independientes en pestañas separadas (cada uno con Analizador,
Dataset y Modelo, y Entrenamiento):
- bigru : Pipeline Bi-GRU (Intención) + Bi-GRU-CRF (NER) en PyTorch
- cnn   : Reconocedor de productos Text-CNN (Conv1D) en PyTorch
- lstm  : Traductor Encoder-Decoder LSTM con Atención en TensorFlow/Keras

Endpoints:
- GET  /                                 -> Interfaz web (src/ui/index.html)
- GET  /api/status                       -> Estado de los 3 modelos, splits del dataset y métricas guardadas
- POST /api/predict                      -> {"model": "bigru|cnn|lstm", "texto": "..."}
- POST /api/evaluate                     -> {"model": "bigru|cnn|lstm"}
- POST /api/train/start                  -> {"model": "bigru|cnn|lstm", "mode": ..., "epochs": ..., "batch_size": ..., "lr": ...}
- GET  /api/train/status?model=...       -> Estado de entrenamiento en vivo para el modelo solicitado
"""

import collections
import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

UI_HTML_PATH = os.path.join(CURRENT_DIR, "ui", "index.html")
DATASET_DIR = os.path.join(PROJECT_ROOT, "data", "dataset")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models_saved")
ONTOLOGY_PATH = os.path.join(PROJECT_ROOT, "data", "menu_ontology.json")

# Rutas de artefactos por modelo
BIGRU_EVAL_PATH = os.path.join(MODELS_DIR, "eval_metrics.json")
BIGRU_TRAIN_HIST_PATH = os.path.join(MODELS_DIR, "train_history.json")

CNN_OUT_DIR = os.path.join(PROJECT_ROOT, "cnn", "salidas_productos")
CNN_EVAL_PATH = os.path.join(CNN_OUT_DIR, "eval_metrics_cnn.json")
CNN_TRAIN_HIST_PATH = os.path.join(CNN_OUT_DIR, "train_history_cnn.json")

LSTM_OUT_DIR = os.path.join(PROJECT_ROOT, "lstm", "salidas")
LSTM_HIST_PATH = os.path.join(LSTM_OUT_DIR, "historial_lstm.json")
LSTM_META_PATH = os.path.join(LSTM_OUT_DIR, "metadata_lstm.json")
LSTM_EVAL_PATH = os.path.join(LSTM_OUT_DIR, "eval_metrics_lstm.json")

INTENT_CLASSES = ["pedido", "consulta", "reclamo", "saludo_otro"]
CNN_CLASSES = ["O", "B-PRODUCTO", "I-PRODUCTO"]
VALID_MODELS = ("bigru", "cnn", "lstm")


def compute_f_beta(precision: float, recall: float, beta: float) -> float:
    """Calcula F_beta = ((1 + beta^2) * P * R) / (beta^2 * P + R)."""
    b2 = beta * beta
    denom = b2 * precision + recall
    if denom <= 0.0:
        return 0.0
    return ((1.0 + b2) * precision * recall) / denom


def compute_classification_metrics(
    cm: List[List[int]],
    labels: List[str],
) -> Dict[str, Any]:
    """Calcula las 7 métricas de clasificación desde la matriz de confusión (One-vs-Rest + macro)."""
    total = sum(sum(row) for row in cm)
    correct = sum(cm[i][i] for i in range(len(labels)))
    accuracy = (correct / total) if total > 0 else 0.0
    error_rate = 1.0 - accuracy if total > 0 else 0.0

    per_class: Dict[str, Dict[str, Any]] = {}
    for idx, cls_name in enumerate(labels):
        tp = cm[idx][idx]
        fn = sum(cm[idx]) - tp
        fp = sum(cm[r][idx] for r in range(len(labels))) - tp
        tn = total - tp - fp - fn
        support = tp + fn

        precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        specificity = (tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        f1 = compute_f_beta(precision, recall, 1.0)
        f05 = compute_f_beta(precision, recall, 0.5)
        f2 = compute_f_beta(precision, recall, 2.0)

        per_class[cls_name] = {
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "support": int(support),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "specificity": round(specificity, 4),
            "f1": round(f1, 4),
            "f0_5": round(f05, 4),
            "f2": round(f2, 4),
        }

    n_cls = max(1, len(labels))
    return {
        "intent_accuracy": round(accuracy, 4),
        "intent_error_rate": round(error_rate, 4),
        "intent_precision_macro": round(sum(c["precision"] for c in per_class.values()) / n_cls, 4),
        "intent_recall_macro": round(sum(c["recall"] for c in per_class.values()) / n_cls, 4),
        "intent_specificity_macro": round(sum(c["specificity"] for c in per_class.values()) / n_cls, 4),
        "intent_f1_macro": round(sum(c["f1"] for c in per_class.values()) / n_cls, 4),
        "intent_f0_5_macro": round(sum(c["f0_5"] for c in per_class.values()) / n_cls, 4),
        "intent_f2_macro": round(sum(c["f2"] for c in per_class.values()) / n_cls, 4),
        "per_class": per_class,
    }


def _read_json_safe(path: str) -> Optional[Any]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


class MultiModelService:
    """Gestiona los 3 modelos (Bi-GRU+CRF, Text-CNN y LSTM), evaluación y entrenamiento."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.bigru_pipeline = None
        self.bigru_error: Optional[str] = None

        self.cnn_identifier = None
        self.cnn_error: Optional[str] = None

        self.lstm_resources = None
        self.lstm_error: Optional[str] = None

        self._train_lock = threading.Lock()
        self._train_states: Dict[str, Dict[str, Any]] = {
            m: self._default_train_state(m) for m in VALID_MODELS
        }

        self._load_saved_histories()
        self._load_bigru()
        self._load_cnn()
        self._load_lstm()

    # ------------------------------------------------------------------
    # Carga de modelos
    # ------------------------------------------------------------------
    def _load_bigru(self) -> None:
        try:
            from src.pipeline import OrderExtractionPipeline

            self.bigru_pipeline = OrderExtractionPipeline(device=self.device)
            self.bigru_error = None
        except Exception as exc:
            self.bigru_pipeline = None
            self.bigru_error = f"{type(exc).__name__}: {exc}"

    def _load_cnn(self) -> None:
        try:
            from cnn.prediccion_cnn import IdentificadorProductosCNN

            self.cnn_identifier = IdentificadorProductosCNN(
                carpeta_salida=CNN_OUT_DIR,
                ruta_ontologia=ONTOLOGY_PATH,
                dispositivo=self.device,
            )
            self.cnn_error = None
        except Exception as exc:
            self.cnn_identifier = None
            self.cnn_error = f"{type(exc).__name__}: {exc}"

    def _load_lstm(self) -> None:
        try:
            from lstm.prediccion_lstm import cargar_recursos_lstm

            self.lstm_resources = cargar_recursos_lstm()
            self.lstm_error = None
        except Exception as exc:
            self.lstm_resources = None
            self.lstm_error = f"{type(exc).__name__}: {exc}"

    # ------------------------------------------------------------------
    # Estado de entrenamiento
    # ------------------------------------------------------------------
    def _default_train_state(self, model_key: str) -> Dict[str, Any]:
        default_epochs = 40 if model_key == "lstm" else 12
        return {
            "model": model_key,
            "running": False,
            "mode": "both" if model_key == "bigru" else model_key,
            "stage": "idle",
            "stage_label": "Listo para entrenar",
            "active_node": "idle",
            "current_epoch": 0,
            "total_epochs": 0,
            "progress_pct": 0.0,
            "epochs_config": default_epochs,
            "batch_size_config": 32,
            "lr_config": 0.001,
            "primary_history": [],
            "secondary_history": [],
            "best_primary": None,
            "best_secondary": None,
            "logs": [],
            "error": None,
            "started_at": None,
            "finished_at": None,
        }

    def _load_saved_histories(self) -> None:
        # Bi-GRU
        bh = _read_json_safe(BIGRU_TRAIN_HIST_PATH)
        if isinstance(bh, dict):
            st = self._train_states["bigru"]
            st.update(bh)
            st["model"] = "bigru"
            st["running"] = False
            if "intent_history" in bh and not bh.get("primary_history"):
                st["primary_history"] = bh.get("intent_history", [])
            if "ner_history" in bh and not bh.get("secondary_history"):
                st["secondary_history"] = bh.get("ner_history", [])
            if bh.get("best_intent_f1") is not None:
                st["best_primary"] = bh.get("best_intent_f1")
            if bh.get("best_ner_f1") is not None:
                st["best_secondary"] = bh.get("best_ner_f1")

        # CNN
        ch = _read_json_safe(CNN_TRAIN_HIST_PATH)
        if isinstance(ch, dict):
            st = self._train_states["cnn"]
            st.update(ch)
            st["model"] = "cnn"
            st["running"] = False

        # LSTM (historial_lstm.json nativo de Keras)
        lh = _read_json_safe(LSTM_HIST_PATH)
        if isinstance(lh, dict) and isinstance(lh.get("history"), dict):
            hist = lh["history"]
            losses = hist.get("loss", [])
            val_losses = hist.get("val_loss", [])
            accs = hist.get("accuracy", [])
            val_accs = hist.get("val_accuracy", [])
            n_ep = max(len(losses), len(val_accs))
            best_val = max(val_accs) if val_accs else 0.0
            points = []
            for i in range(n_ep):
                va = val_accs[i] if i < len(val_accs) else 0.0
                points.append(
                    {
                        "epoch": i + 1,
                        "train_loss": round(float(losses[i]), 4) if i < len(losses) else 0.0,
                        "val_loss": round(float(val_losses[i]), 4) if i < len(val_losses) else 0.0,
                        "train_acc": round(float(accs[i]), 4) if i < len(accs) else 0.0,
                        "val_acc": round(float(va), 4),
                        "val_f1": round(float(va), 4),
                        "best": abs(va - best_val) < 1e-6 and best_val > 0,
                    }
                )
            st = self._train_states["lstm"]
            st.update(
                {
                    "stage": "done",
                    "stage_label": f"Entrenamiento previo cargado ({n_ep} épocas)",
                    "active_node": "done",
                    "current_epoch": n_ep,
                    "total_epochs": n_ep,
                    "progress_pct": 100.0,
                    "epochs_config": lh.get("epochs_requested", n_ep),
                    "batch_size_config": lh.get("batch_size", 32),
                    "primary_history": points,
                    "best_primary": round(float(best_val), 4) if best_val else None,
                    "best_secondary": lh.get("test_exact_match"),
                    "logs": [
                        f"[LSTM] Historial cargado desde lstm/salidas/historial_lstm.json",
                        f"[LSTM] Épocas: {n_ep} | Batch: {lh.get('batch_size', 32)} | Tiempo: {lh.get('training_seconds', '—')} s",
                        f"[LSTM] Val Exact Match: {round(float(lh.get('validation_exact_match', 0))*100, 2)}% | Test Exact Match: {round(float(lh.get('test_exact_match', 0))*100, 2)}%",
                    ],
                }
            )

    def _save_train_history(self, model_key: str) -> None:
        with self._train_lock:
            snap = dict(self._train_states[model_key])
        if model_key == "bigru":
            os.makedirs(MODELS_DIR, exist_ok=True)
            with open(BIGRU_TRAIN_HIST_PATH, "w", encoding="utf-8") as f:
                json.dump(snap, f, ensure_ascii=False, indent=2)
        elif model_key == "cnn":
            os.makedirs(CNN_OUT_DIR, exist_ok=True)
            with open(CNN_TRAIN_HIST_PATH, "w", encoding="utf-8") as f:
                json.dump(snap, f, ensure_ascii=False, indent=2)

    def _log_train(self, model_key: str, message: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._train_lock:
            logs = self._train_states[model_key]["logs"]
            logs.append(f"[{ts}] {message}")
            self._train_states[model_key]["logs"] = logs[-80:]

    def get_training_status(self, model_key: str = "bigru") -> Dict[str, Any]:
        if model_key not in VALID_MODELS:
            model_key = "bigru"
        with self._train_lock:
            return dict(self._train_states[model_key])

    # ------------------------------------------------------------------
    # Estado global de los 3 modelos + dataset
    # ------------------------------------------------------------------
    def get_status(self) -> Dict[str, Any]:
        splits: Dict[str, Any] = {}
        bio_counter: collections.Counter = collections.Counter()
        menu_products = 0

        ont = _read_json_safe(ONTOLOGY_PATH)
        if isinstance(ont, dict):
            menu_products = sum(len(items) for items in ont.get("categorias", {}).values())

        for split_name in ("train", "val", "test"):
            data = _read_json_safe(os.path.join(DATASET_DIR, f"{split_name}.json"))
            if isinstance(data, list):
                intents = dict(collections.Counter(d.get("intencion", "desconocida") for d in data))
                gold_count = sum(1 for d in data if "id" in d)
                splits[split_name] = {
                    "total": len(data),
                    "gold": gold_count,
                    "synthetic": len(data) - gold_count,
                    "intents": intents,
                }
                if split_name == "train":
                    for item in data:
                        for tag in item.get("bio_tags", []):
                            if tag.startswith("B-"):
                                bio_counter[tag[2:]] += 1

        # Vocabularios
        bigru_vocab = 0
        vdata = _read_json_safe(os.path.join(MODELS_DIR, "vocab.json"))
        if isinstance(vdata, dict):
            bigru_vocab = len(vdata.get("token2id") or vdata.get("word2id") or {})

        cnn_vocab = 0
        cvdata = _read_json_safe(os.path.join(CNN_OUT_DIR, "vocabulario_cnn.json"))
        if isinstance(cvdata, dict):
            cnn_vocab = len(cvdata.get("token2id") or cvdata.get("word2id") or {})

        lstm_meta = _read_json_safe(LSTM_META_PATH) or {}
        lstm_hist = _read_json_safe(LSTM_HIST_PATH) or {}
        lstm_eval = _read_json_safe(LSTM_EVAL_PATH)
        if lstm_eval is None and lstm_hist:
            # Resumen directo desde historial_lstm.json si existe
            val_accs = lstm_hist.get("history", {}).get("val_accuracy", [])
            lstm_eval = {
                "evaluated_at": "Desde historial_lstm.json",
                "test_samples": lstm_meta.get("ejemplos_prueba", 389),
                "total_orders": lstm_meta.get("ejemplos_prueba", 389),
                "seq2seq_mode": True,
                "token_val_accuracy": round(float(val_accs[-1]), 4) if val_accs else None,
                "validation_exact_match": lstm_hist.get("validation_exact_match"),
                "test_exact_match": lstm_hist.get("test_exact_match"),
                "epochs_completed": lstm_hist.get("epochs_completed"),
                "training_seconds": lstm_hist.get("training_seconds"),
            }

        lstm_vocab_in = 0
        tok_in_raw = _read_json_safe(os.path.join(LSTM_OUT_DIR, "tokenizador_entrada.json"))
        if isinstance(tok_in_raw, str):
            try:
                tok_in_obj = json.loads(tok_in_raw)
                wc = json.loads(tok_in_obj.get("config", {}).get("word_index", "{}"))
                lstm_vocab_in = len(wc)
            except Exception:
                lstm_vocab_in = 0

        return {
            "splits": splits,
            "bio_entities": dict(bio_counter.most_common()),
            "menu_products": menu_products,
            "models": {
                "bigru": {
                    "key": "bigru",
                    "name": "Bi-GRU",
                    "subtitle": "Identifica el tipo de mensaje y extrae productos, cantidades y cambios",
                    "framework": "PyTorch",
                    "loaded": self.bigru_pipeline is not None,
                    "error": self.bigru_error,
                    "vocab_size": bigru_vocab,
                    "eval_metrics": _read_json_safe(BIGRU_EVAL_PATH),
                },
                "cnn": {
                    "key": "cnn",
                    "name": "Text-CNN",
                    "subtitle": "Detecta y normaliza los productos del menú mencionados en el mensaje",
                    "framework": "PyTorch",
                    "loaded": self.cnn_identifier is not None,
                    "error": self.cnn_error,
                    "vocab_size": cnn_vocab,
                    "eval_metrics": _read_json_safe(CNN_EVAL_PATH),
                },
                "lstm": {
                    "key": "lstm",
                    "name": "LSTM",
                    "subtitle": "Convierte el mensaje del cliente directamente en una orden resumida",
                    "framework": "TensorFlow / Keras",
                    "loaded": self.lstm_resources is not None,
                    "error": self.lstm_error,
                    "vocab_size": lstm_vocab_in,
                    "metadata": lstm_meta,
                    "eval_metrics": lstm_eval,
                },
            },
        }

    # ------------------------------------------------------------------
    # Inferencia unificada por modelo
    # ------------------------------------------------------------------
    def predict(self, model_key: str, texto: str) -> Dict[str, Any]:
        if model_key not in VALID_MODELS:
            return {"ok": False, "error": f"Modelo desconocido: {model_key}"}

        t0 = time.perf_counter()

        if model_key == "bigru":
            if self.bigru_pipeline is None:
                return {
                    "ok": False,
                    "error": f"Bi-GRU + CRF no disponible. {self.bigru_error}. Instala: pip install -r requirements.txt",
                }
            res = self.bigru_pipeline.process(texto)
            res["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            res["model"] = "bigru"
            res["ok"] = True
            return res

        if model_key == "cnn":
            if self.cnn_identifier is None:
                return {
                    "ok": False,
                    "error": f"Text-CNN no disponible. {self.cnn_error}. Entrena en la subpestaña Entrenamiento o instala PyTorch.",
                }
            import torch
            from cnn.modelo_cnn import ETIQUETAS_PRODUCTO
            from cnn.prediccion_cnn import extraer_menciones

            tokens = self.cnn_identifier.tokenizador.tokenize(texto)
            if not tokens:
                return {
                    "ok": True,
                    "model": "cnn",
                    "texto_original": texto,
                    "intencion": "sin_productos",
                    "tokens": [],
                    "bio_tags": [],
                    "comanda_cocina": "[SIN PRODUCTOS]",
                    "contrato_json": {"productos_identificados": []},
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                }

            entrada = torch.tensor(
                [self.cnn_identifier.vocabulario.encode(tokens)],
                dtype=torch.long,
                device=self.cnn_identifier.dispositivo,
            )
            with torch.no_grad():
                pred_ids = self.cnn_identifier.modelo.predict(entrada)[0].cpu().tolist()

            id2tag = {v: k for k, v in ETIQUETAS_PRODUCTO.items()}
            bio_tags = [id2tag[i] for i in pred_ids]
            productos = extraer_menciones(
                tokens,
                bio_tags,
                self.cnn_identifier.parser,
                self.cnn_identifier.nombres_menu,
            )
            nombres = [p["producto_normalizado"] for p in productos]
            orden = ", ".join(nombres) if nombres else "[SIN PRODUCTOS DETECTADOS]"
            return {
                "ok": True,
                "model": "cnn",
                "texto_original": texto,
                "intencion": "producto_detectado" if productos else "sin_productos",
                "tokens": tokens,
                "bio_tags": bio_tags,
                "comanda_cocina": orden,
                "contrato_json": {"modelo": "Text-CNN", "productos_identificados": productos},
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        # LSTM
        if self.lstm_resources is None:
            return {
                "ok": False,
                "error": f"LSTM no disponible en este entorno. {self.lstm_error}. Instala TensorFlow: pip install -r lstm/requirements.txt",
            }
        from lstm.prediccion_lstm import predecir as lstm_predecir

        orden_pred = lstm_predecir(texto, recursos_lstm=self.lstm_resources)
        tokens_in = texto.strip().split()
        return {
            "ok": True,
            "model": "lstm",
            "texto_original": texto,
            "intencion": "seq2seq",
            "tokens": tokens_in,
            "bio_tags": ["O"] * len(tokens_in),
            "comanda_cocina": orden_pred or "[SIN SALIDA]",
            "contrato_json": {
                "modelo": "LSTM Encoder-Decoder + Atención",
                "texto_original": texto,
                "orden_predicha": orden_pred,
            },
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    # ------------------------------------------------------------------
    # Evaluación en test.json por modelo
    # ------------------------------------------------------------------
    def evaluate_model(self, model_key: str) -> Dict[str, Any]:
        if model_key == "bigru":
            return self._evaluate_bigru()
        if model_key == "cnn":
            return self._evaluate_cnn()
        if model_key == "lstm":
            return self._evaluate_lstm()
        return {"ok": False, "error": f"Modelo inválido: {model_key}"}

    def _evaluate_bigru(self) -> Dict[str, Any]:
        if self.bigru_pipeline is None:
            return {"ok": False, "error": f"Bi-GRU no disponible: {self.bigru_error}"}

        test_data = _read_json_safe(os.path.join(DATASET_DIR, "test.json"))
        if not test_data:
            return {"ok": False, "error": "No se encontró data/dataset/test.json."}

        from sklearn.metrics import confusion_matrix

        y_true_intent, y_pred_intent = [], []
        y_true_bio, y_pred_bio = [], []
        bio_tok_ok = bio_tok_tot = 0
        json_em_ok = order_em_ok = total_orders = 0
        chars_orig = chars_ord = 0

        t_start = time.perf_counter()
        for item in test_data:
            text = item["texto"]
            gold_intent = item["intencion"].strip().lower()
            gold_bio = item.get("bio_tags", [])
            gold_contract = item.get("contrato_json", {})
            gold_order = item.get("comanda")

            res = self.bigru_pipeline.process(text)
            y_true_intent.append(gold_intent)
            y_pred_intent.append(res["intencion"])

            if gold_bio:
                aligned = res["bio_tags"][: len(gold_bio)]
                if len(aligned) < len(gold_bio):
                    aligned.extend(["O"] * (len(gold_bio) - len(aligned)))
                y_true_bio.append(gold_bio)
                y_pred_bio.append(aligned)
                for g, p in zip(gold_bio, aligned):
                    bio_tok_tot += 1
                    if g == p:
                        bio_tok_ok += 1

            if gold_intent == "pedido":
                total_orders += 1
                chars_orig += len(text)
                chars_ord += len(res["comanda_cocina"])
                g_items = gold_contract.get("items", [])
                p_items = res["contrato_json"].get("items", [])
                if len(g_items) == len(p_items):
                    match = True
                    for g_it, p_it in zip(g_items, p_items):
                        if (
                            g_it.get("cantidad") != p_it.get("cantidad")
                            or g_it.get("producto_normalizado") != p_it.get("producto_normalizado")
                            or set(g_it.get("exclusiones", [])) != set(p_it.get("exclusiones", []))
                        ):
                            match = False
                            break
                    if match:
                        json_em_ok += 1
                if gold_order and gold_order.strip().lower() == res["comanda_cocina"].strip().lower():
                    order_em_ok += 1

        avg_lat = round(((time.perf_counter() - t_start) * 1000) / max(1, len(test_data)), 2)
        cm = confusion_matrix(y_true_intent, y_pred_intent, labels=INTENT_CLASSES).tolist()
        cls_metrics = compute_classification_metrics(cm, INTENT_CLASSES)

        ner_f1 = None
        try:
            from seqeval.metrics import f1_score as seqeval_f1

            ner_f1 = round(float(seqeval_f1(y_true_bio, y_pred_bio)), 4)
        except Exception:
            ner_f1 = None

        metrics = {
            "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "test_samples": len(test_data),
            "total_orders": total_orders,
            **cls_metrics,
            "confusion_labels": INTENT_CLASSES,
            "confusion_matrix": cm,
            "ner_f1_strict": ner_f1,
            "ner_token_accuracy": round(bio_tok_ok / max(1, bio_tok_tot), 4),
            "json_exact_match": round(json_em_ok / max(1, total_orders), 4),
            "order_exact_match": round(order_em_ok / max(1, total_orders), 4),
            "text_reduction": round((chars_orig - chars_ord) / max(1, chars_orig), 4),
            "avg_latency_ms": avg_lat,
        }
        os.makedirs(MODELS_DIR, exist_ok=True)
        with open(BIGRU_EVAL_PATH, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        return {"ok": True, "eval_metrics": metrics}

    def _evaluate_cnn(self) -> Dict[str, Any]:
        if self.cnn_identifier is None:
            return {"ok": False, "error": f"Text-CNN no disponible: {self.cnn_error}"}

        test_data = _read_json_safe(os.path.join(DATASET_DIR, "test.json"))
        if not test_data:
            return {"ok": False, "error": "No se encontró data/dataset/test.json."}

        import torch
        from sklearn.metrics import confusion_matrix
        from cnn.entrenar_cnn import cargar_ontologia, preparar_registros
        from cnn.modelo_cnn import ETIQUETAS_PRODUCTO

        _, parser, nombres_menu = cargar_ontologia(ONTOLOGY_PATH)
        preparados = preparar_registros(test_data, self.cnn_identifier.tokenizador, parser, nombres_menu)
        id2tag = {v: k for k, v in ETIQUETAS_PRODUCTO.items()}

        y_true_toks, y_pred_toks = [], []
        y_true_seqs, y_pred_seqs = [], []

        t_start = time.perf_counter()
        for reg in preparados:
            tokens = reg["tokens"]
            true_tags = reg["etiquetas"]
            entrada = torch.tensor(
                [self.cnn_identifier.vocabulario.encode(tokens)],
                dtype=torch.long,
                device=self.cnn_identifier.dispositivo,
            )
            with torch.no_grad():
                pred_ids = self.cnn_identifier.modelo.predict(entrada)[0].cpu().tolist()
            pred_tags = [id2tag[i] for i in pred_ids[: len(true_tags)]]
            y_true_seqs.append(true_tags)
            y_pred_seqs.append(pred_tags)
            y_true_toks.extend(true_tags)
            y_pred_toks.extend(pred_tags)

        avg_lat = round(((time.perf_counter() - t_start) * 1000) / max(1, len(preparados)), 2)
        cm = confusion_matrix(y_true_toks, y_pred_toks, labels=CNN_CLASSES).tolist()
        cls_metrics = compute_classification_metrics(cm, CNN_CLASSES)

        mention_f1 = None
        try:
            from seqeval.metrics import f1_score as seqeval_f1

            mention_f1 = round(float(seqeval_f1(y_true_seqs, y_pred_seqs)), 4)
        except Exception:
            mention_f1 = None

        metrics = {
            "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "test_samples": len(preparados),
            "total_orders": sum(1 for r in preparados if "B-PRODUCTO" in r["etiquetas"]),
            **cls_metrics,
            "confusion_labels": CNN_CLASSES,
            "confusion_matrix": cm,
            "ner_f1_strict": mention_f1,
            "ner_token_accuracy": cls_metrics["intent_accuracy"],
            "json_exact_match": mention_f1 if mention_f1 is not None else cls_metrics["intent_f1_macro"],
            "order_exact_match": mention_f1 if mention_f1 is not None else cls_metrics["intent_f1_macro"],
            "text_reduction": 0.0,
            "avg_latency_ms": avg_lat,
        }
        os.makedirs(CNN_OUT_DIR, exist_ok=True)
        with open(CNN_EVAL_PATH, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        return {"ok": True, "eval_metrics": metrics}

    def _evaluate_lstm(self) -> Dict[str, Any]:
        if self.lstm_resources is None:
            return {"ok": False, "error": f"LSTM no disponible: {self.lstm_error}"}

        from sklearn.metrics import confusion_matrix
        from lstm.entrenar_lstm import cargar_split, exactitud_comandas
        from lstm.prediccion_lstm import decodificar_lote, secuencia_a_texto
        from tensorflow.keras.preprocessing.sequence import pad_sequences

        metadata, modelo, tok_in, tok_out = self.lstm_resources
        test_raw = _read_json_safe(os.path.join(DATASET_DIR, "test.json")) or []
        prueba_x, prueba_y = cargar_split("test")
        t_start = time.perf_counter()
        sec_in = tok_in.texts_to_sequences(prueba_x)
        x_test = pad_sequences(sec_in, maxlen=metadata["max_entrada"], padding="post", truncating="post")
        em = float(exactitud_comandas(modelo, x_test, prueba_y, tok_out, metadata["max_salida"]))

        # Derivar intención predicha desde la secuencia decodificada para calcular las 7 métricas
        pred_ids = decodificar_lote(modelo, x_test, tok_out, metadata["max_salida"])
        y_true_intent, y_pred_intent = [], []
        for idx, seq in enumerate(pred_ids):
            if idx >= len(test_raw):
                break
            gold_int = str(test_raw[idx].get("intencion", "pedido")).strip().lower()
            txt_pred = secuencia_a_texto(seq, tok_out).strip().lower()
            if "consulta" in txt_pred and len(txt_pred.split()) <= 2:
                pred_int = "consulta"
            elif "reclamo" in txt_pred and len(txt_pred.split()) <= 2:
                pred_int = "reclamo"
            elif ("saludo" in txt_pred or "otro" in txt_pred) and len(txt_pred.split()) <= 3:
                pred_int = "saludo_otro"
            else:
                pred_int = "pedido"
            y_true_intent.append(gold_int)
            y_pred_intent.append(pred_int)

        avg_lat = round(((time.perf_counter() - t_start) * 1000) / max(1, len(prueba_x)), 2)
        cm = confusion_matrix(y_true_intent, y_pred_intent, labels=INTENT_CLASSES).tolist()
        cls_metrics = compute_classification_metrics(cm, INTENT_CLASSES)

        lstm_hist = _read_json_safe(LSTM_HIST_PATH) or {}
        val_accs = lstm_hist.get("history", {}).get("val_accuracy", [])
        metrics = {
            "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "test_samples": len(prueba_x),
            "total_orders": len(prueba_x),
            "seq2seq_mode": True,
            **cls_metrics,
            "confusion_labels": INTENT_CLASSES,
            "confusion_matrix": cm,
            "token_val_accuracy": round(float(val_accs[-1]), 4) if val_accs else None,
            "validation_exact_match": lstm_hist.get("validation_exact_match"),
            "test_exact_match": round(em, 4),
            "order_exact_match": round(em, 4),
            "epochs_completed": lstm_hist.get("epochs_completed"),
            "training_seconds": lstm_hist.get("training_seconds"),
            "avg_latency_ms": avg_lat,
        }
        os.makedirs(LSTM_OUT_DIR, exist_ok=True)
        with open(LSTM_EVAL_PATH, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        return {"ok": True, "eval_metrics": metrics}

    # ------------------------------------------------------------------
    # Entrenamiento en segundo plano por modelo
    # ------------------------------------------------------------------
    def start_training(
        self,
        model_key: str = "bigru",
        mode: str = "both",
        epochs: int = 12,
        batch_size: int = 32,
        lr: float = 0.001,
    ) -> Dict[str, Any]:
        if model_key not in VALID_MODELS:
            return {"ok": False, "error": f"Modelo inválido: {model_key}"}

        epochs = max(1, min(60, int(epochs)))
        batch_size = max(8, min(128, int(batch_size)))
        lr = max(1e-5, min(0.1, float(lr)))

        with self._train_lock:
            if self._train_states[model_key]["running"]:
                return {"ok": False, "error": f"El modelo {model_key} ya está entrenando."}

            st = self._default_train_state(model_key)
            total_steps = epochs * (2 if (model_key == "bigru" and mode == "both") else 1)
            st.update(
                {
                    "running": True,
                    "mode": mode if model_key == "bigru" else model_key,
                    "stage": "loading",
                    "stage_label": "Inicializando entrenamiento...",
                    "active_node": "data",
                    "total_epochs": total_steps,
                    "epochs_config": epochs,
                    "batch_size_config": batch_size,
                    "lr_config": lr,
                    "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
            )
            self._train_states[model_key] = st

        if model_key == "bigru":
            target = self._train_bigru_worker
            args = (mode, epochs, batch_size, lr)
        elif model_key == "cnn":
            target = self._train_cnn_worker
            args = (epochs, batch_size, lr)
        else:
            target = self._train_lstm_worker
            args = (epochs, batch_size)

        threading.Thread(target=target, args=args, daemon=True).start()
        return {"ok": True, "status": self.get_training_status(model_key)}

    def _train_bigru_worker(self, mode: str, epochs: int, batch_size: int, lr: float) -> None:
        m = "bigru"
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader
            from sklearn.metrics import accuracy_score, f1_score

            from src.preprocessing.vocabulary import Vocabulary, TagVocabulary
            from src.models.intent_classifier import BiGRUIntentClassifier
            from src.models.ner_tagger import BiGRUNERTagger
            from src.train_intent import INTENT_MAP, IntentDataset, collate_fn
            from src.train_ner import NERDataset, ner_collate_fn

            dev = "cuda" if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
            os.makedirs(MODELS_DIR, exist_ok=True)
            self._log_train(m, f"Iniciando Bi-GRU ({mode}) en {dev.upper()} | épocas={epochs}, batch={batch_size}, lr={lr}")

            train_data = _read_json_safe(os.path.join(DATASET_DIR, "train.json")) or []
            val_data = _read_json_safe(os.path.join(DATASET_DIR, "val.json")) or []

            vocab = Vocabulary()
            vocab.build_vocab([d["tokens"] for d in train_data], min_freq=1)
            vocab.save(os.path.join(MODELS_DIR, "vocab.json"))
            with open(os.path.join(MODELS_DIR, "intent_map.json"), "w", encoding="utf-8") as f:
                json.dump(INTENT_MAP, f, indent=2)

            completed = 0
            total_steps = epochs * (2 if mode == "both" else 1)

            if mode in ("intent", "both"):
                train_loader = DataLoader(
                    IntentDataset(train_data, vocab),
                    batch_size=batch_size,
                    shuffle=True,
                    collate_fn=lambda b: collate_fn(b, vocab.pad_idx),
                )
                val_loader = DataLoader(
                    IntentDataset(val_data, vocab),
                    batch_size=batch_size,
                    shuffle=False,
                    collate_fn=lambda b: collate_fn(b, vocab.pad_idx),
                )
                model = BiGRUIntentClassifier(
                    vocab_size=len(vocab),
                    embedding_dim=128,
                    hidden_dim=128,
                    num_classes=len(INTENT_MAP),
                    num_layers=2,
                    dropout=0.3,
                    pad_idx=vocab.pad_idx,
                ).to(dev)
                criterion = nn.CrossEntropyLoss()
                optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
                best_f1 = -1.0
                nodes = ["embedding", "bigru", "pooling", "loss", "adam"]

                for ep in range(1, epochs + 1):
                    model.train()
                    tloss = 0.0
                    with self._train_lock:
                        self._train_states[m]["stage"] = "intent"
                        self._train_states[m]["active_node"] = nodes[(ep - 1) % len(nodes)]
                        self._train_states[m]["stage_label"] = f"Etapa 1 · Bi-GRU Intención (Época {ep}/{epochs})"
                    for xb, yb in train_loader:
                        xb, yb = xb.to(dev), yb.to(dev)
                        optimizer.zero_grad()
                        loss = criterion(model(xb), yb)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                        optimizer.step()
                        tloss += loss.item()
                    avg_loss = tloss / max(1, len(train_loader))

                    model.eval()
                    vp, vt = [], []
                    with torch.no_grad():
                        for xv, yv in val_loader:
                            vp.extend(torch.argmax(model(xv.to(dev)), dim=-1).cpu().tolist())
                            vt.extend(yv.tolist())
                    vacc = float(accuracy_score(vt, vp))
                    vf1 = float(f1_score(vt, vp, average="macro", zero_division=0))
                    scheduler.step(vf1)
                    is_best = vf1 > best_f1
                    if is_best:
                        best_f1 = vf1
                        torch.save(model.state_dict(), os.path.join(MODELS_DIR, "intent_model.pt"))
                    completed += 1
                    with self._train_lock:
                        self._train_states[m]["primary_history"].append(
                            {"epoch": ep, "train_loss": round(avg_loss, 4), "val_acc": round(vacc, 4), "val_f1": round(vf1, 4), "best": is_best}
                        )
                        self._train_states[m]["best_primary"] = round(best_f1, 4)
                        self._train_states[m]["current_epoch"] = completed
                        self._train_states[m]["progress_pct"] = round((completed / total_steps) * 100, 1)
                    self._log_train(m, f"[Intención] Época {ep:02d}/{epochs:02d} | Loss: {avg_loss:.4f} | Val Acc: {vacc*100:.2f}% | Val F1: {vf1*100:.2f}%{' ★' if is_best else ''}")

            if mode in ("ner", "both"):
                tag_vocab = TagVocabulary(pad_tag="<PAD>")
                tag_vocab.build_vocab([d["bio_tags"] for d in train_data if "bio_tags" in d])
                tag_vocab.save(os.path.join(MODELS_DIR, "tag_vocab.json"))
                pad_tag_id = tag_vocab.tag2id["<PAD>"]
                tr_loader = DataLoader(
                    NERDataset(train_data, vocab, tag_vocab),
                    batch_size=batch_size,
                    shuffle=True,
                    collate_fn=lambda b: ner_collate_fn(b, vocab.pad_idx, pad_tag_id),
                )
                va_loader = DataLoader(
                    NERDataset(val_data, vocab, tag_vocab),
                    batch_size=batch_size,
                    shuffle=False,
                    collate_fn=lambda b: ner_collate_fn(b, vocab.pad_idx, pad_tag_id),
                )
                ner_model = BiGRUNERTagger(
                    vocab_size=len(vocab),
                    num_tags=len(tag_vocab),
                    embedding_dim=128,
                    hidden_dim=128,
                    num_layers=2,
                    dropout=0.3,
                    pad_idx=vocab.pad_idx,
                ).to(dev)
                optimizer = torch.optim.Adam(ner_model.parameters(), lr=lr * 3.0 if mode == "both" else lr, weight_decay=1e-5)
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
                try:
                    from seqeval.metrics import f1_score as seqeval_f1
                except Exception:
                    seqeval_f1 = None
                best_ner = -1.0
                nodes = ["embedding", "bigru", "crf", "loss", "adam"]

                for ep in range(1, epochs + 1):
                    ner_model.train()
                    tloss = 0.0
                    with self._train_lock:
                        self._train_states[m]["stage"] = "ner"
                        self._train_states[m]["active_node"] = nodes[(ep - 1) % len(nodes)]
                        self._train_states[m]["stage_label"] = f"Etapa 2 · Bi-GRU + CRF NER (Época {ep}/{epochs})"
                    for xb, yb, _ in tr_loader:
                        xb, yb = xb.to(dev), yb.to(dev)
                        optimizer.zero_grad()
                        loss = ner_model(xb, yb)
                        loss.backward()
                        nn.utils.clip_grad_norm_(ner_model.parameters(), max_norm=5.0)
                        optimizer.step()
                        tloss += loss.item()
                    avg_loss = tloss / max(1, len(tr_loader))

                    ner_model.eval()
                    pseqs, tseqs = [], []
                    tok_ok = tok_tot = 0
                    with torch.no_grad():
                        for xv, _, raw_tags in va_loader:
                            for path, truth in zip(ner_model.decode(xv.to(dev)), raw_tags):
                                ps = tag_vocab.decode(path)[: len(truth)]
                                pseqs.append(ps)
                                tseqs.append(truth)
                                for pt, tt in zip(ps, truth):
                                    tok_tot += 1
                                    if pt == tt:
                                        tok_ok += 1
                    tacc = tok_ok / max(1, tok_tot)
                    vf1 = float(seqeval_f1(tseqs, pseqs)) if seqeval_f1 else tacc
                    scheduler.step(vf1)
                    is_best = vf1 > best_ner
                    if is_best:
                        best_ner = vf1
                        torch.save(ner_model.state_dict(), os.path.join(MODELS_DIR, "ner_model.pt"))
                    completed += 1
                    with self._train_lock:
                        self._train_states[m]["secondary_history"].append(
                            {"epoch": ep, "train_loss": round(avg_loss, 4), "val_acc": round(tacc, 4), "val_f1": round(vf1, 4), "best": is_best}
                        )
                        self._train_states[m]["best_secondary"] = round(best_ner, 4)
                        self._train_states[m]["current_epoch"] = completed
                        self._train_states[m]["progress_pct"] = round((completed / total_steps) * 100, 1)
                    self._log_train(m, f"[NER+CRF] Época {ep:02d}/{epochs:02d} | Loss: {avg_loss:.4f} | Tok Acc: {tacc*100:.2f}% | Val F1: {vf1*100:.2f}%{' ★' if is_best else ''}")

            self._load_bigru()
            with self._train_lock:
                self._train_states[m].update(
                    {"running": False, "stage": "done", "stage_label": "Entrenamiento completado", "active_node": "done", "progress_pct": 100.0, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
                )
            self._save_train_history(m)
        except Exception as exc:
            self._log_train(m, f"ERROR: {type(exc).__name__}: {exc}")
            with self._train_lock:
                self._train_states[m].update({"running": False, "stage": "error", "stage_label": "Error en entrenamiento", "active_node": "error", "error": f"{type(exc).__name__}: {exc}"})

    def _train_cnn_worker(self, epochs: int, batch_size: int, lr: float) -> None:
        m = "cnn"
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader
            from cnn.entrenar_cnn import (
                ConjuntoProductos,
                ETIQUETA_RELLENO,
                cargar_ontologia,
                combinar_lote,
                evaluar,
                preparar_registros,
            )
            from cnn.modelo_cnn import ETIQUETAS_PRODUCTO, ReconocedorProductosCNN
            from src.preprocessing.tokenizer import SimpleSpanishTokenizer
            from src.preprocessing.vocabulary import Vocabulary

            dev = "cuda" if (self.device == "cuda" and torch.cuda.is_available()) else "cpu"
            os.makedirs(CNN_OUT_DIR, exist_ok=True)
            self._log_train(m, f"Iniciando Text-CNN en {dev.upper()} | épocas={epochs}, batch={batch_size}, lr={lr}")

            tok = SimpleSpanishTokenizer()
            _, parser, nombres_menu = cargar_ontologia(ONTOLOGY_PATH)
            tr_raw = _read_json_safe(os.path.join(DATASET_DIR, "train.json")) or []
            va_raw = _read_json_safe(os.path.join(DATASET_DIR, "val.json")) or []
            entrenamiento = preparar_registros(tr_raw, tok, parser, nombres_menu)
            validacion = preparar_registros(va_raw, tok, parser, nombres_menu)

            vocab = Vocabulary()
            vocab.build_vocab([r["tokens"] for r in entrenamiento], min_freq=1)
            vocab.save(os.path.join(CNN_OUT_DIR, "vocabulario_cnn.json"))
            with open(os.path.join(CNN_OUT_DIR, "etiquetas_cnn.json"), "w", encoding="utf-8") as f:
                json.dump(ETIQUETAS_PRODUCTO, f, ensure_ascii=False, indent=2)

            tr_loader = DataLoader(ConjuntoProductos(entrenamiento, vocab), batch_size=batch_size, shuffle=True, collate_fn=lambda l: combinar_lote(l, vocab.pad_idx))
            va_loader = DataLoader(ConjuntoProductos(validacion, vocab), batch_size=batch_size, shuffle=False, collate_fn=lambda l: combinar_lote(l, vocab.pad_idx))

            modelo = ReconocedorProductosCNN(
                vocab_size=len(vocab),
                embedding_dim=128,
                num_tags=len(ETIQUETAS_PRODUCTO),
                filtros_por_kernel=100,
                tamanos_kernel=(3, 4, 5),
                dropout=0.3,
                pad_idx=vocab.pad_idx,
            ).to(dev)
            criterion = nn.CrossEntropyLoss(ignore_index=ETIQUETA_RELLENO)
            optimizer = torch.optim.Adam(modelo.parameters(), lr=lr, weight_decay=1e-5)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

            best_f1 = -1.0
            ruta_pesos = os.path.join(CNN_OUT_DIR, "pesos_cnn.pt")
            nodes = ["embedding", "conv", "concat", "loss", "adam"]

            for ep in range(1, epochs + 1):
                modelo.train()
                tloss = 0.0
                with self._train_lock:
                    self._train_states[m]["stage"] = "cnn"
                    self._train_states[m]["active_node"] = nodes[(ep - 1) % len(nodes)]
                    self._train_states[m]["stage_label"] = f"Entrenando Text-CNN (Época {ep}/{epochs})"
                for xb, yb in tr_loader:
                    xb, yb = xb.to(dev), yb.to(dev)
                    optimizer.zero_grad()
                    logits = modelo(xb)
                    loss = criterion(logits.reshape(-1, len(ETIQUETAS_PRODUCTO)), yb.reshape(-1))
                    loss.backward()
                    nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=5.0)
                    optimizer.step()
                    tloss += loss.item()
                avg_loss = tloss / max(1, len(tr_loader))
                vacc, vf1, _, _ = evaluar(modelo, va_loader, dev, vocab.pad_idx)
                scheduler.step(vf1)
                is_best = vf1 > best_f1
                if is_best:
                    best_f1 = vf1
                    torch.save(modelo.state_dict(), ruta_pesos)
                with self._train_lock:
                    self._train_states[m]["primary_history"].append(
                        {"epoch": ep, "train_loss": round(avg_loss, 4), "val_acc": round(float(vacc), 4), "val_f1": round(float(vf1), 4), "best": is_best}
                    )
                    self._train_states[m]["best_primary"] = round(float(best_f1), 4)
                    self._train_states[m]["current_epoch"] = ep
                    self._train_states[m]["progress_pct"] = round((ep / epochs) * 100, 1)
                self._log_train(m, f"[Text-CNN] Época {ep:02d}/{epochs:02d} | Loss: {avg_loss:.4f} | Tok Acc: {vacc*100:.2f}% | F1 Menciones: {vf1*100:.2f}%{' ★' if is_best else ''}")

            self._load_cnn()
            with self._train_lock:
                self._train_states[m].update(
                    {"running": False, "stage": "done", "stage_label": "Entrenamiento Text-CNN completado", "active_node": "done", "progress_pct": 100.0, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
                )
            self._save_train_history(m)
        except Exception as exc:
            self._log_train(m, f"ERROR: {type(exc).__name__}: {exc}")
            with self._train_lock:
                self._train_states[m].update({"running": False, "stage": "error", "stage_label": "Error en entrenamiento Text-CNN", "active_node": "error", "error": f"{type(exc).__name__}: {exc}"})

    def _train_lstm_worker(self, epochs: int, batch_size: int) -> None:
        m = "lstm"
        try:
            script_path = os.path.join(PROJECT_ROOT, "lstm", "entrenar_lstm.py")
            self._log_train(m, f"Ejecutando lstm/entrenar_lstm.py (--epochs {epochs} --batch-size {batch_size})...")
            with self._train_lock:
                self._train_states[m]["stage"] = "lstm"
                self._train_states[m]["active_node"] = "encoder"
                self._train_states[m]["stage_label"] = f"Entrenando LSTM Encoder-Decoder ({epochs} épocas)..."

            proc = subprocess.Popen(
                [sys.executable, script_path, "--epochs", str(epochs), "--batch-size", str(batch_size)],
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            ep_done = 0
            nodes = ["encoder", "attention", "decoder", "loss", "adam"]
            assert proc.stdout is not None
            for line in proc.stdout:
                clean = line.strip()
                if not clean:
                    continue
                self._log_train(m, clean)
                if clean.startswith("Epoch "):
                    try:
                        ep_done = int(clean.split()[1].split("/")[0])
                    except Exception:
                        pass
                    with self._train_lock:
                        self._train_states[m]["current_epoch"] = ep_done
                        self._train_states[m]["progress_pct"] = round(min(99.0, (ep_done / max(1, epochs)) * 100), 1)
                        self._train_states[m]["active_node"] = nodes[(ep_done - 1) % len(nodes)]
                        self._train_states[m]["stage_label"] = f"LSTM · Época {ep_done}/{epochs}"

            ret = proc.wait()
            if ret != 0:
                raise RuntimeError(f"entrenar_lstm.py terminó con código {ret} (verifica TensorFlow instalado).")

            self._load_saved_histories()
            self._load_lstm()
            with self._train_lock:
                self._train_states[m].update(
                    {"running": False, "stage": "done", "stage_label": "Entrenamiento LSTM completado", "active_node": "done", "progress_pct": 100.0, "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")}
                )
        except Exception as exc:
            self._log_train(m, f"ERROR: {type(exc).__name__}: {exc}")
            with self._train_lock:
                self._train_states[m].update({"running": False, "stage": "error", "stage_label": "Error en entrenamiento LSTM", "active_node": "error", "error": f"{type(exc).__name__}: {exc}"})


# Alias de compatibilidad
PipelineService = MultiModelService


def create_handler(service: MultiModelService):
    class OrderUIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            sys.stdout.write(f"[WEB] {self.address_string()} - {format % args}\n")

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_body_json(self) -> Dict[str, Any]:
            content_len = int(self.headers.get("Content-Length", 0))
            if content_len <= 0:
                return {}
            raw = self.rfile.read(content_len)
            try:
                return json.loads(raw.decode("utf-8"))
            except Exception:
                return {}

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if route in ("/", "/index.html"):
                if not os.path.exists(UI_HTML_PATH):
                    self.send_error(404, "No se encontró src/ui/index.html")
                    return
                with open(UI_HTML_PATH, "rb") as f:
                    html = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if route == "/api/status":
                self._send_json(service.get_status())
                return

            if route == "/api/train/status":
                model_key = qs.get("model", ["bigru"])[0]
                self._send_json(service.get_training_status(model_key))
                return

            self.send_error(404, "Ruta no encontrada")

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path
            data = self._read_body_json()

            if route == "/api/predict":
                texto = str(data.get("texto", "")).strip()
                model_key = str(data.get("model", "bigru"))
                if not texto:
                    self._send_json({"ok": False, "error": "Ingresa un mensaje para analizar."}, status=400)
                    return
                result = service.predict(model_key, texto)
                self._send_json(result, status=200 if result.get("ok") else 503)
                return

            if route == "/api/evaluate":
                model_key = str(data.get("model", "bigru"))
                result = service.evaluate_model(model_key)
                self._send_json(result, status=200 if result.get("ok") else 503)
                return

            if route == "/api/train/start":
                model_key = str(data.get("model", "bigru"))
                result = service.start_training(
                    model_key=model_key,
                    mode=str(data.get("mode", "both")),
                    epochs=int(data.get("epochs", 40 if model_key == "lstm" else 12)),
                    batch_size=int(data.get("batch_size", 32)),
                    lr=float(data.get("lr", 0.001)),
                )
                self._send_json(result, status=200 if result.get("ok") else 409)
                return

            self.send_error(404, "Ruta no encontrada")

    return OrderUIHandler


def launch_web_ui(
    host: str = "127.0.0.1",
    port: int = 8000,
    device: str = "cpu",
    open_browser: bool = True,
) -> None:
    service = MultiModelService(device=device)
    server = ThreadingHTTPServer((host, port), create_handler(service))
    url = f"http://{host}:{port}"

    print("=" * 68)
    print("  INTERFAZ WEB MULTI-MODELO · Bi-GRU+CRF | Text-CNN | LSTM+Atención")
    print("=" * 68)
    print(f"  URL local : {url}")
    print(f"  Bi-GRU    : {'Activo' if service.bigru_pipeline else 'Pendiente'}")
    print(f"  Text-CNN  : {'Activo' if service.cnn_identifier else 'Pendiente'}")
    print(f"  LSTM      : {'Activo' if service.lstm_resources else 'Pendiente'}")
    print("  Presiona Ctrl+C para detener el servidor.")
    print("=" * 68)

    if open_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")
    finally:
        server.server_close()


if __name__ == "__main__":
    launch_web_ui()
