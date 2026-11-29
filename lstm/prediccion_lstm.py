import os
import json
import argparse

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SALIDAS_DIR = os.path.join(BASE_DIR, "salidas")


def cargar_json(nombre):
    with open(os.path.join(SALIDAS_DIR, nombre), "r", encoding="utf-8") as archivo:
        return json.load(archivo)


def cargar_recursos_lstm():
    metadata = cargar_json("metadata_lstm.json")
    if metadata.get("architecture_version") != 2:
        raise RuntimeError(
            "El modelo LSTM guardado es de una versión anterior. "
            "Vuelve a entrenarlo antes de predecir."
        )
    modelo = load_model(os.path.join(SALIDAS_DIR, "modelo_lstm.keras"))
    tokenizador_entrada = tokenizer_from_json(
        cargar_json("tokenizador_entrada.json")
    )
    tokenizador_salida = tokenizer_from_json(
        cargar_json("tokenizador_salida.json")
    )
    return metadata, modelo, tokenizador_entrada, tokenizador_salida


def decodificar_lote(modelo, entradas, tokenizador_salida, max_salida):
    start_id = tokenizador_salida.word_index.get("inicio")
    end_id = tokenizador_salida.word_index.get("fin")
    if start_id is None or end_id is None:
        raise ValueError("El vocabulario de salida no contiene inicio/fin.")

    secuencias = np.full((len(entradas), 1), start_id, dtype=np.int32)
    terminadas = np.zeros(len(entradas), dtype=bool)
    forbidden_ids = [0, start_id]
    unknown_id = tokenizador_salida.word_index.get("<unk>")
    if unknown_id is not None:
        forbidden_ids.append(unknown_id)

    for _ in range(max_salida - 1):
        probabilidades = modelo(
            [entradas, secuencias], training=False
        ).numpy()[:, -1, :]
        probabilidades[:, forbidden_ids] = -np.inf
        siguientes = np.argmax(probabilidades, axis=-1).astype(np.int32)
        siguientes[terminadas] = 0
        secuencias = np.concatenate([secuencias, siguientes[:, None]], axis=1)
        terminadas |= siguientes == end_id
        if np.all(terminadas):
            break
    return secuencias


def secuencia_a_texto(secuencia, tokenizador_salida):
    start_id = tokenizador_salida.word_index["inicio"]
    end_id = tokenizador_salida.word_index["fin"]
    palabras = []
    for indice in secuencia:
        indice = int(indice)
        if indice == end_id:
            break
        if indice in (0, start_id):
            continue
        palabra = tokenizador_salida.index_word.get(indice, "")
        if palabra and palabra != "<unk>":
            palabras.append(palabra)
    return " ".join(palabras)


def predecir(texto, recursos_lstm=None):
    if recursos_lstm is None:
        recursos_lstm = cargar_recursos_lstm()

    metadata, modelo, tokenizador_entrada, tokenizador_salida = recursos_lstm
    secuencia = tokenizador_entrada.texts_to_sequences([texto.lower().strip()])
    entrada = pad_sequences(
        secuencia,
        maxlen=metadata["max_entrada"],
        padding="post",
        truncating="post",
    )
    ids = decodificar_lote(modelo, entrada, tokenizador_salida, metadata["max_salida"])
    return secuencia_a_texto(ids[0], tokenizador_salida)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--texto", type=str, help="Texto para predecir")
    args = parser.parse_args()

    if args.texto:
        print(predecir(args.texto))
    else:
        while True:
            pedido = input("Pedido: ").strip()
            if pedido.lower() in {"salir", "exit", "quit", "q"}:
                break
            if pedido:
                print("Predicción:", predecir(pedido))
