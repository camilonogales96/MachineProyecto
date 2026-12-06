"""
Servidor web ligero (sin dependencias externas) para la interfaz gráfica
del Sistema de Extracción y Síntesis de Pedidos de Restaurante.

Endpoints:
- GET  /              -> Interfaz web (src/ui/index.html)
- GET  /api/status    -> Estado del modelo, vocabulario, estadísticas del dataset y métricas guardadas
- POST /api/predict   -> Ejecuta OrderExtractionPipeline sobre {"texto": "..."}
- POST /api/evaluate  -> Evalúa el modelo en data/dataset/test.json y guarda models_saved/eval_metrics.json
"""

import collections
import json
import os
import sys
import threading
import time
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
EVAL_CACHE_PATH = os.path.join(MODELS_DIR, "eval_metrics.json")
TRAIN_HISTORY_PATH = os.path.join(MODELS_DIR, "train_history.json")

INTENT_CLASSES = ["pedido", "consulta", "reclamo", "saludo_otro"]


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
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0  # Sensibilidad / TPR
        specificity = (tn / (tn + fp)) if (tn + fp) > 0 else 0.0  # Especificidad / TNR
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
    macro_precision = sum(c["precision"] for c in per_class.values()) / n_cls
    macro_recall = sum(c["recall"] for c in per_class.values()) / n_cls
    macro_specificity = sum(c["specificity"] for c in per_class.values()) / n_cls
    macro_f1 = sum(c["f1"] for c in per_class.values()) / n_cls
    macro_f05 = sum(c["f0_5"] for c in per_class.values()) / n_cls
    macro_f2 = sum(c["f2"] for c in per_class.values()) / n_cls

    return {
        "intent_accuracy": round(accuracy, 4),
        "intent_error_rate": round(error_rate, 4),
        "intent_precision_macro": round(macro_precision, 4),
        "intent_recall_macro": round(macro_recall, 4),
        "intent_specificity_macro": round(macro_specificity, 4),
        "intent_f1_macro": round(macro_f1, 4),
        "intent_f0_5_macro": round(macro_f05, 4),
        "intent_f2_macro": round(macro_f2, 4),
        "per_class": per_class,
    }


class PipelineService:
    """Gestiona la carga del pipeline PyTorch, estadísticas del dataset y evaluación."""

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.pipeline = None
        self.load_error: Optional[str] = None
        self._train_lock = threading.Lock()
        self._train_state: Dict[str, Any] = self._default_train_state()
        self._load_saved_train_history()
        self._load_pipeline()

    def _default_train_state(self) -> Dict[str, Any]:
        return {
            "running": False,
            "mode": "both",
            "stage": "idle",
            "stage_label": "Listo para entrenar",
            "active_node": "idle",
            "current_epoch": 0,
            "total_epochs": 0,
            "progress_pct": 0.0,
            "epochs_config": 12,
            "batch_size_config": 32,
            "lr_config": 0.001,
            "intent_history": [],
            "ner_history": [],
            "best_intent_f1": None,
            "best_ner_f1": None,
            "logs": [],
            "error": None,
            "started_at": None,
            "finished_at": None,
        }

    def _load_saved_train_history(self) -> None:
        if os.path.exists(TRAIN_HISTORY_PATH):
            try:
                with open(TRAIN_HISTORY_PATH, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                self._train_state.update(saved)
                self._train_state["running"] = False
            except Exception:
                pass

    def _save_train_history(self) -> None:
        os.makedirs(MODELS_DIR, exist_ok=True)
        with self._train_lock:
            snapshot = dict(self._train_state)
        with open(TRAIN_HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(snapshot, f, ensure_ascii=False, indent=2)

    def _log_train(self, message: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._train_lock:
            self._train_state["logs"].append(f"[{ts}] {message}")
            self._train_state["logs"] = self._train_state["logs"][-80:]

    def get_training_status(self) -> Dict[str, Any]:
        with self._train_lock:
            return dict(self._train_state)

    def start_training(
        self,
        mode: str = "both",
        epochs: int = 12,
        batch_size: int = 32,
        lr: float = 0.001,
    ) -> Dict[str, Any]:
        if mode not in ("intent", "ner", "both"):
            return {"ok": False, "error": "Modo de entrenamiento inválido."}

        epochs = max(1, min(30, int(epochs)))
        batch_size = max(8, min(128, int(batch_size)))
        lr = max(1e-5, min(0.1, float(lr)))

        with self._train_lock:
            if self._train_state["running"]:
                return {"ok": False, "error": "Ya hay un entrenamiento en curso."}

            self._train_state = self._default_train_state()
            self._train_state.update(
                {
                    "running": True,
                    "mode": mode,
                    "stage": "loading",
                    "stage_label": "Cargando PyTorch y datasets...",
                    "active_node": "data",
                    "total_epochs": epochs * (2 if mode == "both" else 1),
                    "epochs_config": epochs,
                    "batch_size_config": batch_size,
                    "lr_config": lr,
                    "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
            )

        worker = threading.Thread(
            target=self._run_training_worker,
            args=(mode, epochs, batch_size, lr),
            daemon=True,
        )
        worker.start()
        return {"ok": True, "status": self.get_training_status()}

    def _run_training_worker(
        self,
        mode: str,
        epochs: int,
        batch_size: int,
        lr: float,
    ) -> None:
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

            self._log_train(f"Iniciando entrenamiento ({mode}) en {dev.upper()} | épocas={epochs}, batch={batch_size}, lr={lr}")

            with open(os.path.join(DATASET_DIR, "train.json"), "r", encoding="utf-8") as f:
                train_data = json.load(f)
            with open(os.path.join(DATASET_DIR, "val.json"), "r", encoding="utf-8") as f:
                val_data = json.load(f)

            self._log_train(f"Datasets cargados: {len(train_data)} train, {len(val_data)} val.")

            # Construir/cargar vocabulario
            vocab_path = os.path.join(MODELS_DIR, "vocab.json")
            vocab = Vocabulary()
            vocab.build_vocab([d["tokens"] for d in train_data], min_freq=1)
            vocab.save(vocab_path)
            with open(os.path.join(MODELS_DIR, "intent_map.json"), "w", encoding="utf-8") as f:
                json.dump(INTENT_MAP, f, indent=2)
            self._log_train(f"Vocabulario actualizado: {len(vocab)} tokens.")

            completed_steps = 0
            total_steps = epochs * (2 if mode == "both" else 1)

            # -------- ETAPA 1: Bi-GRU INTENCIÓN --------
            if mode in ("intent", "both"):
                with self._train_lock:
                    self._train_state["stage"] = "intent"
                    self._train_state["stage_label"] = "Etapa 1 · Entrenando Bi-GRU (Intención)"
                    self._train_state["active_node"] = "embedding"

                train_ds = IntentDataset(train_data, vocab)
                val_ds = IntentDataset(val_data, vocab)
                train_loader = DataLoader(
                    train_ds,
                    batch_size=batch_size,
                    shuffle=True,
                    collate_fn=lambda b: collate_fn(b, vocab.pad_idx),
                )
                val_loader = DataLoader(
                    val_ds,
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
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode="max", factor=0.5, patience=2
                )

                best_f1 = -1.0
                intent_path = os.path.join(MODELS_DIR, "intent_model.pt")
                nodes_cycle = ["embedding", "bigru", "pooling", "loss", "adam"]

                for ep in range(1, epochs + 1):
                    model.train()
                    total_loss = 0.0
                    with self._train_lock:
                        self._train_state["active_node"] = nodes_cycle[(ep - 1) % len(nodes_cycle)]
                        self._train_state["stage_label"] = f"Etapa 1 · Bi-GRU Intención (Época {ep}/{epochs})"

                    for x_b, y_b in train_loader:
                        x_b, y_b = x_b.to(dev), y_b.to(dev)
                        optimizer.zero_grad()
                        logits = model(x_b)
                        loss = criterion(logits, y_b)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                        optimizer.step()
                        total_loss += loss.item()

                    avg_loss = total_loss / max(1, len(train_loader))

                    model.eval()
                    v_preds, v_targets = [], []
                    with torch.no_grad():
                        for x_v, y_v in val_loader:
                            logits = model(x_v.to(dev))
                            v_preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())
                            v_targets.extend(y_v.tolist())

                    val_acc = float(accuracy_score(v_targets, v_preds))
                    val_f1 = float(f1_score(v_targets, v_preds, average="macro", zero_division=0))
                    scheduler.step(val_f1)
                    curr_lr = float(optimizer.param_groups[0]["lr"])

                    is_best = val_f1 > best_f1
                    if is_best:
                        best_f1 = val_f1
                        torch.save(model.state_dict(), intent_path)

                    completed_steps += 1
                    point = {
                        "epoch": ep,
                        "train_loss": round(avg_loss, 4),
                        "val_acc": round(val_acc, 4),
                        "val_f1": round(val_f1, 4),
                        "lr": round(curr_lr, 6),
                        "best": is_best,
                    }
                    with self._train_lock:
                        self._train_state["intent_history"].append(point)
                        self._train_state["best_intent_f1"] = round(best_f1, 4)
                        self._train_state["current_epoch"] = completed_steps
                        self._train_state["progress_pct"] = round((completed_steps / total_steps) * 100, 1)

                    star = " ★ mejor" if is_best else ""
                    self._log_train(
                        f"[Intención] Época {ep:02d}/{epochs:02d} | Loss: {avg_loss:.4f} | Val Acc: {val_acc*100:.2f}% | Val F1: {val_f1*100:.2f}%{star}"
                    )

            # -------- ETAPA 2: Bi-GRU + CRF NER --------
            if mode in ("ner", "both"):
                with self._train_lock:
                    self._train_state["stage"] = "ner"
                    self._train_state["stage_label"] = "Etapa 2 · Entrenando Bi-GRU + CRF (NER)"
                    self._train_state["active_node"] = "crf"

                tag_vocab = TagVocabulary(pad_tag="<PAD>")
                tag_vocab.build_vocab([d["bio_tags"] for d in train_data if "bio_tags" in d])
                tag_vocab.save(os.path.join(MODELS_DIR, "tag_vocab.json"))
                pad_tag_id = tag_vocab.tag2id["<PAD>"]

                train_ner_ds = NERDataset(train_data, vocab, tag_vocab)
                val_ner_ds = NERDataset(val_data, vocab, tag_vocab)
                train_ner_loader = DataLoader(
                    train_ner_ds,
                    batch_size=batch_size,
                    shuffle=True,
                    collate_fn=lambda b: ner_collate_fn(b, vocab.pad_idx, pad_tag_id),
                )
                val_ner_loader = DataLoader(
                    val_ner_ds,
                    batch_size=batch_size,
                    shuffle=False,
                    collate_fn=lambda b: ner_collate_fn(b, vocab.pad_idx, pad_tag_id),
                )

                ner_lr = lr * 3.0 if mode == "both" else lr
                ner_model = BiGRUNERTagger(
                    vocab_size=len(vocab),
                    num_tags=len(tag_vocab),
                    embedding_dim=128,
                    hidden_dim=128,
                    num_layers=2,
                    dropout=0.3,
                    pad_idx=vocab.pad_idx,
                ).to(dev)

                optimizer = torch.optim.Adam(ner_model.parameters(), lr=ner_lr, weight_decay=1e-5)
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode="max", factor=0.5, patience=2
                )

                try:
                    from seqeval.metrics import f1_score as seqeval_f1
                except Exception:
                    seqeval_f1 = None

                best_ner_f1 = -1.0
                ner_path = os.path.join(MODELS_DIR, "ner_model.pt")
                ner_nodes = ["embedding", "bigru", "crf", "loss", "adam"]

                for ep in range(1, epochs + 1):
                    ner_model.train()
                    total_loss = 0.0
                    with self._train_lock:
                        self._train_state["active_node"] = ner_nodes[(ep - 1) % len(ner_nodes)]
                        self._train_state["stage_label"] = f"Etapa 2 · Bi-GRU + CRF NER (Época {ep}/{epochs})"

                    for x_b, y_b, _ in train_ner_loader:
                        x_b, y_b = x_b.to(dev), y_b.to(dev)
                        optimizer.zero_grad()
                        loss = ner_model(x_b, y_b)
                        loss.backward()
                        nn.utils.clip_grad_norm_(ner_model.parameters(), max_norm=5.0)
                        optimizer.step()
                        total_loss += loss.item()

                    avg_loss = total_loss / max(1, len(train_ner_loader))

                    ner_model.eval()
                    pred_seqs, true_seqs = [], []
                    tok_ok, tok_tot = 0, 0
                    with torch.no_grad():
                        for x_v, _, raw_tags in val_ner_loader:
                            paths = ner_model.decode(x_v.to(dev))
                            for path, truth in zip(paths, raw_tags):
                                p_str = tag_vocab.decode(path)[: len(truth)]
                                pred_seqs.append(p_str)
                                true_seqs.append(truth)
                                for pt, tt in zip(p_str, truth):
                                    tok_tot += 1
                                    if pt == tt:
                                        tok_ok += 1

                    tok_acc = tok_ok / max(1, tok_tot)
                    val_f1 = float(seqeval_f1(true_seqs, pred_seqs)) if seqeval_f1 else tok_acc
                    scheduler.step(val_f1)
                    curr_lr = float(optimizer.param_groups[0]["lr"])

                    is_best = val_f1 > best_ner_f1
                    if is_best:
                        best_ner_f1 = val_f1
                        torch.save(ner_model.state_dict(), ner_path)

                    completed_steps += 1
                    point = {
                        "epoch": ep,
                        "train_loss": round(avg_loss, 4),
                        "val_acc": round(tok_acc, 4),
                        "val_f1": round(val_f1, 4),
                        "lr": round(curr_lr, 6),
                        "best": is_best,
                    }
                    with self._train_lock:
                        self._train_state["ner_history"].append(point)
                        self._train_state["best_ner_f1"] = round(best_ner_f1, 4)
                        self._train_state["current_epoch"] = completed_steps
                        self._train_state["progress_pct"] = round((completed_steps / total_steps) * 100, 1)

                    star = " ★ mejor" if is_best else ""
                    self._log_train(
                        f"[NER+CRF] Época {ep:02d}/{epochs:02d} | CRF Loss: {avg_loss:.4f} | Tok Acc: {tok_acc*100:.2f}% | Val F1: {val_f1*100:.2f}%{star}"
                    )

            # Recargar pipeline en memoria con los nuevos pesos
            with self._train_lock:
                self._train_state["stage"] = "reloading"
                self._train_state["stage_label"] = "Recargando nuevos pesos en el analizador..."
                self._train_state["active_node"] = "done"

            self._load_pipeline()
            self._log_train("Entrenamiento finalizado y pesos recargados en memoria.")

            with self._train_lock:
                self._train_state["running"] = False
                self._train_state["stage"] = "done"
                self._train_state["stage_label"] = "Entrenamiento completado"
                self._train_state["progress_pct"] = 100.0
                self._train_state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

            self._save_train_history()
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            self._log_train(f"ERROR: {err_msg}")
            with self._train_lock:
                self._train_state["running"] = False
                self._train_state["stage"] = "error"
                self._train_state["stage_label"] = "Error durante el entrenamiento"
                self._train_state["active_node"] = "error"
                self._train_state["error"] = err_msg

    def _load_pipeline(self) -> None:
        try:
            from src.pipeline import OrderExtractionPipeline

            self.pipeline = OrderExtractionPipeline(device=self.device)
            self.load_error = None
        except Exception as exc:
            self.pipeline = None
            self.load_error = f"{type(exc).__name__}: {exc}"

    def get_status(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {
            "model_loaded": self.pipeline is not None,
            "engine": "Bi-GRU + Bi-GRU-CRF (PyTorch)" if self.pipeline else "Sin PyTorch (instalar requirements.txt)",
            "load_error": self.load_error,
            "device": self.device,
            "vocab_size": 0,
            "splits": {},
            "bio_entities": {},
            "menu_products": 0,
            "eval_metrics": None,
        }

        vocab_path = os.path.join(MODELS_DIR, "vocab.json")
        if os.path.exists(vocab_path):
            with open(vocab_path, "r", encoding="utf-8") as f:
                vdata = json.load(f)
            t2i = vdata.get("token2id") or vdata.get("word2id") or {}
            stats["vocab_size"] = len(t2i)

        if os.path.exists(ONTOLOGY_PATH):
            with open(ONTOLOGY_PATH, "r", encoding="utf-8") as f:
                ont = json.load(f)
            stats["menu_products"] = sum(
                len(items) for items in ont.get("categorias", {}).values()
            )

        bio_counter: collections.Counter = collections.Counter()
        for split_name in ("train", "val", "test"):
            spath = os.path.join(DATASET_DIR, f"{split_name}.json")
            if os.path.exists(spath):
                with open(spath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                intents = dict(collections.Counter(d.get("intencion", "desconocida") for d in data))
                gold_count = sum(1 for d in data if "id" in d)
                stats["splits"][split_name] = {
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

        stats["bio_entities"] = dict(bio_counter.most_common())

        if os.path.exists(EVAL_CACHE_PATH):
            try:
                with open(EVAL_CACHE_PATH, "r", encoding="utf-8") as f:
                    stats["eval_metrics"] = json.load(f)
            except Exception:
                stats["eval_metrics"] = None

        return stats

    def predict(self, texto: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        if self.pipeline is None:
            return {
                "ok": False,
                "error": (
                    "El modelo PyTorch no está cargado en este entorno. "
                    f"Detalle: {self.load_error}. "
                    "Instala dependencias con: pip install -r requirements.txt"
                ),
            }

        res = self.pipeline.process(texto)
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        res["latency_ms"] = latency_ms
        res["ok"] = True
        return res

    def evaluate_test_set(self) -> Dict[str, Any]:
        if self.pipeline is None:
            return {
                "ok": False,
                "error": (
                    "No se puede ejecutar la evaluación porque PyTorch no está instalado. "
                    f"Detalle: {self.load_error}"
                ),
            }

        test_path = os.path.join(DATASET_DIR, "test.json")
        if not os.path.exists(test_path):
            return {"ok": False, "error": "No se encontró data/dataset/test.json."}

        from sklearn.metrics import confusion_matrix

        with open(test_path, "r", encoding="utf-8") as f:
            test_data = json.load(f)

        y_true_intent: List[str] = []
        y_pred_intent: List[str] = []
        y_true_bio: List[List[str]] = []
        y_pred_bio: List[List[str]] = []

        bio_tok_ok = 0
        bio_tok_tot = 0
        json_exact_matches = 0
        order_exact_matches = 0
        total_orders = 0
        total_chars_orig = 0
        total_chars_order = 0

        t_start = time.perf_counter()
        for item in test_data:
            text = item["texto"]
            gold_intent = item["intencion"].strip().lower()
            gold_bio = item.get("bio_tags", [])
            gold_contract = item.get("contrato_json", {})
            gold_order = item.get("comanda")

            result = self.pipeline.process(text)
            pred_intent = result["intencion"]
            pred_bio = result["bio_tags"]
            pred_contract = result["contrato_json"]
            pred_order = result["comanda_cocina"]

            y_true_intent.append(gold_intent)
            y_pred_intent.append(pred_intent)

            if gold_bio:
                aligned = pred_bio[: len(gold_bio)]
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
                total_chars_orig += len(text)
                total_chars_order += len(pred_order)

                g_items = gold_contract.get("items", [])
                p_items = pred_contract.get("items", [])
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
                        json_exact_matches += 1

                if gold_order and gold_order.strip().lower() == pred_order.strip().lower():
                    order_exact_matches += 1

        elapsed_ms = (time.perf_counter() - t_start) * 1000
        avg_latency_ms = round(elapsed_ms / max(1, len(test_data)), 2)

        cm = confusion_matrix(y_true_intent, y_pred_intent, labels=INTENT_CLASSES).tolist()
        cls_metrics = compute_classification_metrics(cm, INTENT_CLASSES)

        ner_f1 = None
        try:
            from seqeval.metrics import f1_score as seqeval_f1

            ner_f1 = round(float(seqeval_f1(y_true_bio, y_pred_bio)), 4)
        except Exception:
            ner_f1 = None

        ner_tok_acc = round(bio_tok_ok / max(1, bio_tok_tot), 4)
        json_em = round(json_exact_matches / max(1, total_orders), 4)
        order_em = round(order_exact_matches / max(1, total_orders), 4)
        text_reduction = round(
            (total_chars_orig - total_chars_order) / max(1, total_chars_orig), 4
        )

        metrics = {
            "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "test_samples": len(test_data),
            "total_orders": total_orders,
            **cls_metrics,
            "confusion_labels": INTENT_CLASSES,
            "confusion_matrix": cm,
            "ner_f1_strict": ner_f1,
            "ner_token_accuracy": ner_tok_acc,
            "json_exact_match": json_em,
            "order_exact_match": order_em,
            "text_reduction": text_reduction,
            "avg_latency_ms": avg_latency_ms,
        }

        os.makedirs(MODELS_DIR, exist_ok=True)
        with open(EVAL_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)

        return {"ok": True, "eval_metrics": metrics}


def create_handler(service: PipelineService):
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

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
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

            if self.path == "/api/status":
                self._send_json(service.get_status())
                return

            if self.path == "/api/train/status":
                self._send_json(service.get_training_status())
                return

            self.send_error(404, "Ruta no encontrada")

        def do_POST(self) -> None:
            if self.path == "/api/predict":
                content_len = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(content_len)
                try:
                    data = json.loads(raw.decode("utf-8"))
                except Exception:
                    self._send_json({"ok": False, "error": "JSON inválido"}, status=400)
                    return

                texto = str(data.get("texto", "")).strip()
                if not texto:
                    self._send_json({"ok": False, "error": "Ingresa un mensaje para analizar."}, status=400)
                    return

                result = service.predict(texto)
                status = 200 if result.get("ok") else 503
                self._send_json(result, status=status)
                return

            if self.path == "/api/evaluate":
                result = service.evaluate_test_set()
                status = 200 if result.get("ok") else 503
                self._send_json(result, status=status)
                return

            if self.path == "/api/train/start":
                content_len = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(content_len) if content_len > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8"))
                except Exception:
                    data = {}
                result = service.start_training(
                    mode=str(data.get("mode", "both")),
                    epochs=int(data.get("epochs", 12)),
                    batch_size=int(data.get("batch_size", 32)),
                    lr=float(data.get("lr", 0.001)),
                )
                status = 200 if result.get("ok") else 409
                self._send_json(result, status=status)
                return

            self.send_error(404, "Ruta no encontrada")

    return OrderUIHandler


def launch_web_ui(
    host: str = "127.0.0.1",
    port: int = 8000,
    device: str = "cpu",
    open_browser: bool = True,
) -> None:
    service = PipelineService(device=device)
    server = ThreadingHTTPServer((host, port), create_handler(service))
    url = f"http://{host}:{port}"

    print("=" * 65)
    print("  INTERFAZ WEB · SISTEMA DE SÍNTESIS DE PEDIDOS (Bi-GRU + CRF)")
    print("=" * 65)
    print(f"  URL local   : {url}")
    print(f"  Motor       : {'Bi-GRU + CRF activo' if service.pipeline else 'Pendiente (instalar torch)'}")
    print("  Presiona Ctrl+C para detener el servidor.")
    print("=" * 65)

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
