import os
import json
import random
import argparse
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding, LSTM, Dense, Attention, Concatenate
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

if __package__:
    from .prediccion_lstm import decodificar_lote
else:
    from prediccion_lstm import decodificar_lote


PROYECTO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATOS_DIR = os.path.join(PROYECTO, "data", "dataset")
SALIDAS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "salidas")


def cargar_split(nombre):
    ruta = os.path.join(DATOS_DIR, f"{nombre}.json")
    with open(ruta, "r", encoding="utf-8") as archivo:
        registros = json.load(archivo)

    entradas, objetivos = [], []
    for registro in registros:
        texto = str(registro.get("texto", "")).strip()
        comanda = str(registro.get("comanda", "")).strip()
        if texto and comanda:
            entradas.append(texto.lower())
            objetivos.append(f"inicio {comanda.lower()} fin")
    return entradas, objetivos


def preparar_decodificador(secuencias, max_salida):
    decoder_inputs = [secuencia[:-1] for secuencia in secuencias]
    decoder_targets = [secuencia[1:] for secuencia in secuencias]
    max_decoder = max_salida - 1

    entradas = pad_sequences(
        decoder_inputs, maxlen=max_decoder, padding="post", truncating="post"
    )
    objetivos = pad_sequences(
        decoder_targets, maxlen=max_decoder, padding="post", truncating="post"
    )
    pesos = (objetivos != 0).astype(np.float32)
    return entradas, objetivos, pesos


def construir_modelo(vocabulario_entrada, vocabulario_salida):
    encoder_input = Input(shape=(None,), dtype="int32", name="encoder_input")
    encoder_embedding = Embedding(
        vocabulario_entrada, 96, mask_zero=True, name="encoder_embedding"
    )(encoder_input)
    encoder_outputs, state_h, state_c = LSTM(
        128, return_sequences=True, return_state=True, name="encoder_lstm"
    )(encoder_embedding)

    decoder_input = Input(shape=(None,), dtype="int32", name="decoder_input")
    decoder_embedding = Embedding(
        vocabulario_salida, 96, mask_zero=True, name="decoder_embedding"
    )(decoder_input)
    decoder_outputs = LSTM(
        128, return_sequences=True, name="decoder_lstm"
    )(decoder_embedding, initial_state=[state_h, state_c])

    context = Attention(name="attention")([decoder_outputs, encoder_outputs])
    combined = Concatenate(name="decoder_context")([decoder_outputs, context])
    predictions = Dense(vocabulario_salida, activation="softmax", name="token_output")(
        combined
    )
    return Model([encoder_input, decoder_input], predictions)


def exactitud_comandas(modelo, entradas, objetivos, tokenizador_salida, max_salida):
    predicciones = decodificar_lote(
        modelo, entradas, tokenizador_salida, max_salida
    )
    esperadas = tokenizador_salida.texts_to_sequences(objetivos)
    fin_id = tokenizador_salida.word_index["fin"]

    def recortar_fin(secuencia):
        resultado = []
        for indice in secuencia:
            indice = int(indice)
            if indice == 0:
                break
            resultado.append(indice)
            if indice == fin_id:
                break
        return resultado

    aciertos = sum(
        recortar_fin(prediccion) == recortar_fin(esperada)
        for prediccion, esperada in zip(predicciones, esperadas)
    )
    return aciertos / len(esperadas) if esperadas else 0.0


def main():
    parser = argparse.ArgumentParser(
        description="Entrena un modelo LSTM encoder-decoder con atención."
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    tf.random.set_seed(42)

    entrenar_x, entrenar_y = cargar_split("train")
    validar_x, validar_y = cargar_split("val")
    prueba_x, prueba_y = cargar_split("test")
    if not entrenar_x:
        raise RuntimeError("No se encontraron ejemplos con texto y comanda en train.json")
    if not validar_x:
        raise RuntimeError("No se encontraron ejemplos con texto y comanda en val.json")

    tokenizador_entrada = Tokenizer(oov_token="<unk>")
    tokenizador_entrada.fit_on_texts(entrenar_x)

    tokenizador_salida = Tokenizer(oov_token="<unk>")
    tokenizador_salida.fit_on_texts(entrenar_y)

    secuencia_entrada = tokenizador_entrada.texts_to_sequences(entrenar_x)
    secuencia_salida = tokenizador_salida.texts_to_sequences(entrenar_y)
    secuencia_validacion_entrada = tokenizador_entrada.texts_to_sequences(validar_x)
    secuencia_validacion_salida = tokenizador_salida.texts_to_sequences(validar_y)
    secuencia_prueba_entrada = tokenizador_entrada.texts_to_sequences(prueba_x)

    max_entrada = min(160, max(len(secuencia) for secuencia in secuencia_entrada))
    max_salida = min(80, max(len(secuencia) for secuencia in secuencia_salida))

    x_entrenamiento = pad_sequences(
        secuencia_entrada, maxlen=max_entrada, padding="post", truncating="post"
    )
    x_validacion = pad_sequences(
        secuencia_validacion_entrada,
        maxlen=max_entrada,
        padding="post",
        truncating="post",
    )
    x_prueba = pad_sequences(
        secuencia_prueba_entrada,
        maxlen=max_entrada,
        padding="post",
        truncating="post",
    )
    decoder_entrenamiento, y_entrenamiento, peso_entrenamiento = preparar_decodificador(
        secuencia_salida, max_salida
    )
    decoder_validacion, y_validacion, peso_validacion = preparar_decodificador(
        secuencia_validacion_salida, max_salida
    )

    modelo = construir_modelo(
        len(tokenizador_entrada.word_index) + 1,
        len(tokenizador_salida.word_index) + 1,
    )
    modelo.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        weighted_metrics=["accuracy"],
    )

    os.makedirs(SALIDAS_DIR, exist_ok=True)
    inicio_entrenamiento = time.time()
    historial = modelo.fit(
        [x_entrenamiento, decoder_entrenamiento],
        y_entrenamiento,
        sample_weight=peso_entrenamiento,
        epochs=max(1, min(args.epochs, 200)),
        batch_size=max(1, min(args.batch_size, 256)),
        validation_data=(
            [x_validacion, decoder_validacion],
            y_validacion,
            peso_validacion,
        ),
        callbacks=[
            EarlyStopping(
                monitor="val_loss", patience=6, restore_best_weights=True
            )
        ],
        verbose=1,
    )
    tiempo_entrenamiento = round(time.time() - inicio_entrenamiento, 2)

    exactitud_validacion = exactitud_comandas(
        modelo, x_validacion, validar_y, tokenizador_salida, max_salida
    )
    exactitud_prueba = exactitud_comandas(
        modelo, x_prueba, prueba_y, tokenizador_salida, max_salida
    )

    modelo.save(os.path.join(SALIDAS_DIR, "modelo_lstm.keras"))
    with open(
        os.path.join(SALIDAS_DIR, "tokenizador_entrada.json"), "w", encoding="utf-8"
    ) as archivo:
        json.dump(tokenizador_entrada.to_json(), archivo, ensure_ascii=False)
    with open(
        os.path.join(SALIDAS_DIR, "tokenizador_salida.json"), "w", encoding="utf-8"
    ) as archivo:
        json.dump(tokenizador_salida.to_json(), archivo, ensure_ascii=False)

    metadata = {
        "max_entrada": max_entrada,
        "max_salida": max_salida,
        "architecture_version": 2,
        "ejemplos_entrenamiento": len(entrenar_x),
        "ejemplos_validacion": len(validar_x),
        "ejemplos_prueba": len(prueba_x),
        "dataset": ["train.json", "val.json", "test.json (solo evaluación)"],
        "arquitectura": "encoder-decoder LSTM con atención y teacher forcing",
        "padding_excluido_de_loss_y_accuracy": True,
    }
    with open(
        os.path.join(SALIDAS_DIR, "metadata_lstm.json"), "w", encoding="utf-8"
    ) as archivo:
        json.dump(metadata, archivo, ensure_ascii=False, indent=2)

    with open(
        os.path.join(SALIDAS_DIR, "historial_lstm.json"), "w", encoding="utf-8"
    ) as archivo:
        json.dump(
            {
                "history": historial.history,
                "epochs_requested": args.epochs,
                "epochs_completed": len(historial.history.get("loss", [])),
                "batch_size": args.batch_size,
                "training_seconds": tiempo_entrenamiento,
                "validation_exact_match": round(float(exactitud_validacion), 4),
                "test_exact_match": round(float(exactitud_prueba), 4),
            },
            archivo,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Exactitud de comanda completa en validación: {exactitud_validacion:.2%}")
    print(f"Exactitud de comanda completa en prueba: {exactitud_prueba:.2%}")
    print(f"Modelo guardado en: {SALIDAS_DIR}")


if __name__ == "__main__":
    main()
