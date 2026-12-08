"""
Capa de Relaciones y Vinculación de Entidades.
Asocia CANTIDADES, UNIDADES, EXCLUSIONES, INGREDIENTES y SUSTITUCIONES a su PRODUCTO correspondiente
en función de estructura sintáctica, cercanía y cláusulas conjuntivas.
"""

from typing import List, Dict, Any, Optional


DEFAULT_CANTIDADES = {
    "un": 1, "uno": 1, "una": 1, "unas": 1, "unos": 1,
    "dos": 2, "par": 2, "doble": 2, "dobles": 2,
    "tres": 3, "triple": 3, "triples": 3,
    "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7,
    "ocho": 8, "nueve": 9, "diez": 10, "once": 11, "doce": 12,
    "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6,
    "7": 7, "8": 8, "9": 9, "10": 10, "11": 11, "12": 12,
}

DEFAULT_UNIDADES = {
    "porción", "porcion", "porciones", "orden", "órdenes", "ordenes",
    "lata", "latas", "botella", "botellas", "vaso", "vasos",
    "caja", "cajas", "combo", "combos", "paquete", "paquetes",
    "unidad", "unidades", "plato", "platos",
}

CLAUSE_SEPARATORS = {",", "y", "e", "más", "mas", "además", "ademas", ";", "."}
NON_INGREDIENT_NOISE = DEFAULT_UNIDADES | {"de", "del", "la", "el", "los", "las", "un", "una", "doble", "triple", "por"}


def extract_chunks(tokens: List[str], tags: List[str]) -> List[Dict[str, Any]]:
    """
    Convierte una secuencia de tags BIO en una lista de entidades (chunks) con sus posiciones.
    Soporta: PRODUCTO, CANTIDAD, UNIDAD, NEGACION, EXCLUSION, INGREDIENTE, MODIFICACION, SUST_DE, SUST_A.
    """
    chunks = []
    curr_type = None
    curr_tokens = []
    start_idx = 0

    for i, (tok, tag) in enumerate(zip(tokens, tags)):
        if tag.startswith("B-"):
            if curr_type:
                chunks.append({
                    "type": curr_type,
                    "text": " ".join(curr_tokens),
                    "tokens": curr_tokens,
                    "start": start_idx,
                    "end": i,
                })
            curr_type = tag[2:]
            curr_tokens = [tok]
            start_idx = i
        elif tag.startswith("I-"):
            tag_type = tag[2:]
            if curr_type == tag_type:
                curr_tokens.append(tok)
            else:
                if curr_type:
                    chunks.append({
                        "type": curr_type,
                        "text": " ".join(curr_tokens),
                        "tokens": curr_tokens,
                        "start": start_idx,
                        "end": i,
                    })
                curr_type = tag_type
                curr_tokens = [tok]
                start_idx = i
        else:  # 'O'
            if curr_type:
                chunks.append({
                    "type": curr_type,
                    "text": " ".join(curr_tokens),
                    "tokens": curr_tokens,
                    "start": start_idx,
                    "end": i,
                })
                curr_type = None
                curr_tokens = []

    if curr_type:
        chunks.append({
            "type": curr_type,
            "text": " ".join(curr_tokens),
            "tokens": curr_tokens,
            "start": start_idx,
            "end": len(tokens),
        })

    return chunks


class OrderRelationExtractor:
    """
    Vincula las entidades extraídas para estructurar los items de un pedido,
    delimitando correctamente el ámbito izquierdo (cantidad/unidad) y derecho
    (exclusiones/ingredientes/sustituciones) de cada producto.
    """

    def __init__(self, ontology: Optional[Dict[str, Any]] = None):
        self.ontology = ontology or {}
        self.cantidades_lexicas = dict(DEFAULT_CANTIDADES)
        for k, v in self.ontology.get("cantidades_lexicas", {}).items():
            self.cantidades_lexicas[str(k).lower().strip()] = int(v)

        self.unidades_validas = set(DEFAULT_UNIDADES)
        for u in self.ontology.get("unidades", []):
            self.unidades_validas.add(str(u).lower().strip())

        self.ingredientes_validos = {
            str(ing).lower().strip()
            for ing in self.ontology.get("ingredientes_modificables", [])
        }

    def parse_cantidad(self, cant_text: str) -> int:
        cant_text = cant_text.lower().strip()
        if cant_text.isdigit():
            return int(cant_text)
        return self.cantidades_lexicas.get(cant_text, 1)

    def _find_left_prefix_start(self, tokens: List[str], prod_start: int, min_bound: int) -> int:
        """
        Determina dónde empieza la frase nominal (cantidad + unidad + 'de') inmediatamente
        a la izquierda de un producto, sin cruzar separadores de cláusula ni otros productos.
        """
        pos = prod_start - 1
        prefix_start = prod_start
        while pos >= min_bound:
            tok = tokens[pos].lower().strip()
            if tok in CLAUSE_SEPARATORS:
                break
            if (
                tok.isdigit()
                or tok in self.cantidades_lexicas
                or tok in self.unidades_validas
                or tok in ("de", "del", "grande", "grandes", "mediana", "chica")
            ):
                prefix_start = pos
                pos -= 1
            else:
                break
        return prefix_start

    def extract_relations(self, tokens: List[str], bio_tags: List[str]) -> List[Dict[str, Any]]:
        chunks = extract_chunks(tokens, bio_tags)
        product_chunks = [c for c in chunks if c["type"] == "PRODUCTO"]
        if not product_chunks:
            return []

        # Calcular el inicio del prefijo (cantidad/unidad) de cada producto
        prefix_starts: List[int] = []
        for i, prod in enumerate(product_chunks):
            min_bound = product_chunks[i - 1]["end"] if i > 0 else 0
            prefix_starts.append(self._find_left_prefix_start(tokens, prod["start"], min_bound))

        items = []
        for i, prod in enumerate(product_chunks):
            left_bound = prefix_starts[i]
            right_bound = prefix_starts[i + 1] if i + 1 < len(product_chunks) else len(tokens)

            cantidad = 1
            unidad = None
            exclusiones: List[str] = []
            ingredientes: List[str] = []
            modificaciones: List[str] = []
            sustituciones: List[Dict[str, str]] = []

            # 1. Prefijo izquierdo [left_bound, prod["start"]): cantidad y unidad
            left_chunks = [c for c in chunks if c["start"] >= left_bound and c["end"] <= prod["start"]]
            found_qty = False
            for lc in left_chunks:
                t = lc["type"]
                txt = lc["text"].lower().strip()
                if t == "CANTIDAD":
                    cantidad = self.parse_cantidad(txt)
                    found_qty = True
                elif t == "UNIDAD":
                    unidad = lc["text"]

            # Respaldo léxico en el prefijo izquierdo (ej. "doble porción de papas",
            # "una porción doble de papas", "tres latas de cerveza")
            for idx in range(left_bound, prod["start"]):
                tok = tokens[idx].lower().strip()
                if tok in self.unidades_validas and unidad is None:
                    unidad = tokens[idx]
                if tok.isdigit() or tok in self.cantidades_lexicas:
                    val = self.parse_cantidad(tok)
                    # Prioriza multiplicadores explícitos > 1 (ej. "una porción doble" -> 2)
                    if not found_qty or (val > 1 and cantidad == 1):
                        cantidad = val
                        found_qty = True

            # 2. Ámbito derecho [prod["end"], right_bound): exclusiones, ingredientes y sustituciones
            right_chunks = [c for c in chunks if c["start"] >= prod["end"] and c["end"] <= right_bound]
            pending_sust_de: Optional[str] = None

            for rc in right_chunks:
                t = rc["type"]
                txt = rc["text"].strip()
                txt_low = txt.lower()
                if t == "EXCLUSION":
                    if txt_low not in NON_INGREDIENT_NOISE and txt not in exclusiones:
                        exclusiones.append(txt)
                elif t == "INGREDIENTE":
                    if txt_low not in NON_INGREDIENT_NOISE and (
                        not self.ingredientes_validos or txt_low in self.ingredientes_validos
                    ):
                        if txt not in ingredientes:
                            ingredientes.append(txt)
                elif t == "MODIFICACION":
                    if txt_low not in NON_INGREDIENT_NOISE and txt not in modificaciones:
                        modificaciones.append(txt)
                elif t == "SUST_DE":
                    pending_sust_de = txt
                elif t == "SUST_A":
                    if pending_sust_de:
                        sustituciones.append({"de": pending_sust_de, "a": txt})
                        pending_sust_de = None

            items.append({
                "producto": prod["text"],
                "cantidad": cantidad,
                "unidad": unidad,
                "ingredientes": ingredientes,
                "modificaciones": modificaciones,
                "exclusiones": exclusiones,
                "sustituciones": sustituciones,
            })

        return items
