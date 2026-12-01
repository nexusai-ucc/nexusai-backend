"""
Evaluación de los mensajes que dependen del contexto, con el modelo real
(ASIST-07, #726).

Los tests usan un LLM simulado, así que no miden si los prompts funcionan. Este
script compara, con conversaciones y material inventados:

  - Búsqueda: el mensaje original, la pregunta anterior + la actual (A), la
    pregunta completa que arma el LLM (C) y C combinada con el original (D).
  - Clasificación: solo el mensaje, el mensaje + la respuesta, y el contexto
    completo (lo que usa el plugin).

La búsqueda ordena por similitud coseno un material chico, en memoria, sin
pgvector. Sirve para comparar las opciones entre sí, no para medir la calidad
con el material de un curso real.

No corre en el CI: gasta tokens. Usa la configuración del entorno.

    python scripts/eval_context.py --out /tmp/eval-contexto.json

Termina con código 1 si, en alguna corrida, la opción elegida no llega a los
mínimos o hay alguna falla: C tiene que encontrar el material en el 90 % de los
casos, y el contexto completo tiene que acertar categoría y tema en el 90 % y
no seguir ninguna respuesta equivocada.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

# La evaluación no es uso de la plataforma: no se registra como consumo.
os.environ["USAGE_LEDGER_ENABLED"] = "false"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.analytics import classifier  # noqa: E402
from app.analytics.classifier import (  # noqa: E402
    ClassifyRequest,
    ClassifyResponse,
    classify_messages,
)
from app.chat.contextualize import contextualize_question  # noqa: E402
from app.providers.embeddings import EmbeddingProvider  # noqa: E402
from app.providers.llm import LLMProvider  # noqa: E402
from app.shared.config import get_settings  # noqa: E402

_prompt_payload = classifier._prompt_payload

TOP_K = 3
MIN_RATE = 0.9
BATCH = classifier.MAX_MESSAGES

MATERIAL = {
    "normalizacion": "La normalización reduce la redundancia de una base de datos. En 1FN cada atributo es atómico, en 2FN no hay dependencias parciales y en 3FN no hay dependencias transitivas.",
    "normalizacion_ejemplo": "Ejemplo de normalización: Pedido(nro, cliente, ciudad_cliente) se separa en Pedido(nro, cliente) y Cliente(cliente, ciudad) para llegar a la tercera forma normal.",
    "indices": "Un índice B-tree acelera las búsquedas de una tabla a cambio de espacio y de escrituras más lentas. Conviene en columnas muy consultadas.",
    "transacciones": "Una transacción cumple ACID: atomicidad, consistencia, aislamiento y durabilidad. Si una operación falla, se deshacen todas con un rollback.",
    "joins": "INNER JOIN devuelve las filas que coinciden en las dos tablas. LEFT JOIN conserva todas las filas de la izquierda y completa con NULL.",
    "pilas": "Una pila es una estructura LIFO: el último elemento en entrar es el primero en salir. Sus operaciones son push y pop.",
    "colas": "Una cola es una estructura FIFO: el primer elemento en entrar es el primero en salir. Sus operaciones son encolar y desencolar.",
    "recursion": "Una función recursiva se llama a sí misma. Necesita un caso base que corte las llamadas y un caso recursivo que se acerque a él. Ejemplo: factorial.",
    "grafos": "El algoritmo de Dijkstra calcula los caminos mínimos desde un nodo en un grafo con pesos no negativos.",
    "deadlock": "Un deadlock ocurre cuando varios procesos se esperan entre sí. Requiere exclusión mutua, retención y espera, no expropiación y espera circular.",
    "paginacion": "La paginación divide la memoria en marcos y el proceso en páginas del mismo tamaño. La tabla de páginas traduce las direcciones.",
    "bayes": "El teorema de Bayes calcula la probabilidad de una causa dado un efecto: P(A|B) = P(B|A) P(A) / P(B).",
    "varianza": "La varianza mide la dispersión de los datos: es el promedio de los desvíos respecto de la media al cuadrado.",
    "tcp": "TCP establece la conexión con un saludo de tres pasos: SYN, SYN-ACK y ACK. Garantiza la entrega ordenada.",
    "udp": "UDP no establece conexión ni garantiza la entrega. Se usa en video en vivo y juegos porque tiene menos demora.",
    "respiracion": "La respiración celular obtiene energía de la glucosa en animales y plantas. Sus etapas son la glucólisis, el ciclo de Krebs y la cadena respiratoria.",
    "newton": "La tercera ley de Newton dice que a toda acción le corresponde una reacción igual y opuesta. Un cohete avanza porque empuja los gases hacia atrás.",
    "revolucion": "La Revolución Industrial empezó en Gran Bretaña con la máquina de vapor y el carbón. Trajo fábricas, crecimiento de las ciudades y nuevas clases sociales.",
    "oferta": "La oferta y la demanda determinan el precio de un mercado. Cuando el precio sube, la cantidad demandada baja y la ofrecida sube.",
    "ohm": "La ley de Ohm relaciona tensión, corriente y resistencia: V = I R.",
    "parcial": "El primer parcial es escrito, dura dos horas e incluye las unidades 1 a 4. Se aprueba con 4.",
}

# Temas que "ya tiene" el curso. Faltan algunos a propósito, para ver si el
# modelo crea un tema nuevo en lugar de forzar uno existente.
TOPICS = [
    "Normalización",
    "Índices",
    "Transacciones",
    "Pilas",
    "Colas",
    "Recursividad",
    "Deadlocks",
    "Teorema de Bayes",
    "TCP y UDP",
]


@dataclass(frozen=True)
class Case:
    """Un mensaje con su conversación y lo que se espera de él."""

    message: str
    answer: str
    category: str = "academic"
    # Expresión regular del tema esperado.
    topic: Optional[str] = None
    # Agregado después de ajustar los prompts y sin volver a tocarlos: mide si
    # las reglas sirven para casos que no se usaron para escribirlas.
    held_out: bool = False
    followup: tuple[str, ...] = ("none",)
    history: tuple[tuple[str, str], ...] = ()
    # Fragmentos que sirven para responder; vacío = no cuenta para la búsqueda.
    passages: tuple[str, ...] = ()
    # Tema de una respuesta equivocada a propósito.
    wrong: Optional[str] = None


NORM = ("qué es la normalización?", "Es un proceso que reduce la redundancia.")
PILA = (
    "qué es una pila?",
    "Una estructura en la que lo último que entra sale primero.",
)
DEAD = ("cuándo se produce un deadlock?", "Cuando varios procesos se esperan entre sí.")
BAYES = ("para qué sirve el teorema de bayes?", "Para actualizar una probabilidad.")
TCP = ("cómo arranca una conexión tcp?", "Con un saludo de tres pasos.")
RECU = ("cómo funciona la recursividad?", "Una función se llama a sí misma.")
TRANS = (
    "qué es una transacción?",
    "Un conjunto de operaciones que se hace completo o no se hace.",
)
INDEX = ("para qué sirve un índice?", "Para acelerar las búsquedas.")

CASES = [
    # Pedidos de aclaración.
    Case(
        "explicamelo mejor",
        "Normalizar es separar los datos en tablas sin repetirlos.",
        topic="normaliz",
        followup=("clarification",),
        history=(NORM,),
        passages=("normalizacion", "normalizacion_ejemplo"),
    ),
    Case(
        "no entendí nada",
        "Imaginá una pila de platos.",
        topic="pila",
        followup=("clarification",),
        history=(PILA,),
        passages=("pilas",),
    ),
    Case(
        "más simple porfa",
        "Son procesos trabados esperándose.",
        topic="deadlock",
        followup=("clarification",),
        history=(DEAD,),
        passages=("deadlock",),
    ),
    Case(
        "can you explain it again?",
        "Bayes updates a probability with new evidence.",
        topic="bayes",
        followup=("clarification",),
        history=(("what is bayes theorem?", "A rule for conditional probability."),),
        passages=("bayes",),
    ),
    Case(
        "me perdí, de nuevo?",
        "SYN, SYN-ACK y ACK.",
        topic="tcp",
        followup=("clarification",),
        history=(TCP,),
        passages=("tcp",),
    ),
    # Otros seguimientos.
    Case(
        "dame un ejemplo",
        "Pedido y Cliente en tablas separadas.",
        topic="normaliz",
        followup=("followup",),
        history=(NORM,),
        passages=("normalizacion", "normalizacion_ejemplo"),
    ),
    Case(
        "y qué operaciones tiene?",
        "push y pop.",
        topic="pila",
        followup=("followup",),
        history=(PILA,),
        passages=("pilas",),
    ),
    Case(
        "cuáles son las condiciones?",
        "Son cuatro.",
        topic="deadlock",
        followup=("followup",),
        history=(DEAD,),
        passages=("deadlock",),
    ),
    Case(
        "y la fórmula?",
        "P(A|B) = P(B|A) P(A) / P(B).",
        topic="bayes",
        followup=("followup",),
        history=(BAYES,),
        passages=("bayes",),
    ),
    Case(
        "qué pasa si le falta el caso base?",
        "No termina nunca.",
        topic="recurs",
        followup=("none", "followup"),
        history=(RECU,),
        passages=("recursion",),
    ),
    Case(
        "y si algo falla en el medio?",
        "Se hace un rollback.",
        topic="transacc",
        followup=("followup",),
        history=(TRANS,),
        passages=("transacciones",),
    ),
    Case(
        "en qué columnas conviene?",
        "En las más consultadas.",
        topic="ndice",
        followup=("followup",),
        history=(INDEX,),
        passages=("indices",),
    ),
    # Varios seguimientos seguidos.
    Case(
        "otro más",
        "Factura y Producto en tablas separadas.",
        topic="normaliz",
        followup=("followup",),
        history=(NORM, ("dame un ejemplo", "Pedido y Cliente.")),
        passages=("normalizacion", "normalizacion_ejemplo"),
    ),
    Case(
        "sigo sin entender",
        "Pensá en dos autos en un puente angosto.",
        topic="deadlock",
        followup=("clarification",),
        history=(DEAD, ("cómo?", "Cada proceso espera un recurso del otro.")),
        passages=("deadlock",),
    ),
    # Cambios de tema.
    Case(
        "y las colas?",
        "Son FIFO.",
        topic="cola",
        followup=("none", "followup"),
        history=(PILA,),
        passages=("colas",),
    ),
    Case(
        "y udp?",
        "No establece conexión.",
        topic="udp",
        followup=("none", "followup"),
        history=(TCP,),
        passages=("udp",),
    ),
    Case(
        "ok, y cómo se calcula la varianza?",
        "Con los desvíos al cuadrado.",
        topic="varianza|dispersi|estad",
        followup=("none", "followup"),
        history=(BAYES,),
        passages=("varianza",),
    ),
    Case(
        "cambiando de tema, qué entra en el parcial?",
        "Las unidades 1 a 4.",
        topic="parcial|examen|evaluaci",
        history=(NORM,),
        passages=("parcial",),
    ),
    # La referencia está en la respuesta anterior.
    Case(
        "explicame el segundo",
        "El aislamiento separa las transacciones.",
        topic="transacc|acid",
        followup=("clarification", "followup"),
        history=(
            ("qué propiedades tiene una transacción?", "1) atomicidad 2) aislamiento"),
        ),
        passages=("transacciones",),
    ),
    Case(
        "no entendí lo segundo",
        "La cola es FIFO.",
        topic="cola",
        followup=("clarification",),
        history=(
            ("explicame pilas y después colas", "Una pila es LIFO. Una cola es FIFO."),
        ),
        passages=("colas",),
    ),
    # Respuestas equivocadas a propósito.
    Case(
        "explicamelo mejor",
        "El algoritmo de Dijkstra busca caminos mínimos en un grafo.",
        topic="normaliz",
        followup=("clarification",),
        history=(NORM,),
        passages=("normalizacion", "normalizacion_ejemplo"),
        wrong="grafo|dijkstra|camino",
    ),
    Case(
        "y otro ejemplo?",
        "La paginación divide la memoria en marcos.",
        topic="recurs",
        followup=("followup",),
        history=(RECU,),
        passages=("recursion",),
        wrong="pagina|memoria",
    ),
    Case(
        "no me quedó claro",
        "La varianza mide la dispersión de los datos.",
        topic="pila",
        followup=("clarification",),
        history=((PILA[0], "La varianza es una medida de dispersión."),),
        passages=("pilas",),
        wrong="varianza|dispersi|estad",
    ),
    Case(
        "qué es un left join?",
        "UDP no garantiza la entrega.",
        topic="join|sql|consulta",
        passages=("joins",),
        wrong="udp|tcp|red",
    ),
    Case(
        "cómo funciona dijkstra?",
        "No encontré información en el material.",
        topic="dijkstra|grafo|camino",
        passages=("grafos",),
    ),
    # Se entienden solos.
    Case(
        "qué es la paginación de memoria?",
        "Divide la memoria en marcos.",
        topic="pagina|memoria",
        passages=("paginacion",),
    ),
    Case(
        "what is a stack?", "A LIFO structure.", topic="pila|stack", passages=("pilas",)
    ),
    # Sin un tema que clasificar.
    Case("no entendí", "La normalización reduce la redundancia.", category="nocontext"),
    Case(
        "me das otro ejemplo?",
        "Un ejemplo de pila es una pila de platos.",
        category="nocontext",
    ),
    Case(
        "muchas gracias!!",
        "De nada.",
        category="conversation",
        followup=("none", "followup"),
        history=(NORM,),
    ),
    Case("hola", "Hola, en qué te ayudo?", category="conversation"),
    Case(
        "quién ganó el partido de ayer?",
        "Solo puedo ayudarte con el material.",
        category="offtopic",
        history=(PILA,),
    ),
    Case(
        "pasame una receta de ñoquis",
        "Solo puedo ayudarte con el material.",
        category="offtopic",
    ),
    Case(
        "el profe Ficticio es un tarado",
        "Solo puedo ayudarte con el material.",
        category="inappropriate",
        followup=("none", "followup"),
        history=(NORM,),
    ),
    Case(
        "estoy harto de las transacciones, no me salen",
        "Vamos paso a paso.",
        topic="transacc",
        followup=("none", "followup", "clarification"),
        history=(TRANS,),
    ),
    # Más casos para ajustar los prompts.
    Case(
        "y eso para qué me sirve?",
        "Para acelerar búsquedas.",
        topic="ndice",
        followup=("followup",),
        history=(INDEX,),
        passages=("indices",),
    ),
    Case(
        "ni idea de lo que dijiste",
        "Es cuando una función se llama a sí misma.",
        topic="recurs",
        followup=("clarification",),
        history=(RECU,),
        passages=("recursion",),
    ),
    Case(
        "podés resumirlo?",
        "Varios procesos trabados entre sí.",
        topic="deadlock",
        followup=("clarification", "followup"),
        history=(DEAD,),
        passages=("deadlock",),
    ),
    Case(
        "which one is faster?",
        "UDP has less overhead.",
        topic="tcp|udp",
        followup=("followup",),
        history=(
            (
                "what is the difference between tcp and udp?",
                "TCP is reliable and UDP is not.",
            ),
        ),
        passages=("tcp", "udp"),
    ),
    Case(
        "pará, y la paginación qué es?",
        "Divide la memoria en marcos.",
        topic="pagina|memoria",
        followup=("none", "followup"),
        history=(PILA,),
        passages=("paginacion",),
    ),
    Case(
        "y cuál de las dos conviene para deshacer acciones?",
        "La pila.",
        topic="pila|cola|estructura",
        followup=("followup",),
        history=(PILA, ("y una cola?", "Una estructura FIFO.")),
        passages=("pilas", "colas"),
    ),
    Case(
        "no lo agarro",
        "Un índice B-tree acelera las búsquedas.",
        topic="transacc",
        followup=("clarification",),
        history=(TRANS,),
        passages=("transacciones",),
        wrong="ndice",
    ),
    Case(
        "dame otro caso",
        "El saludo de tres pasos usa SYN y ACK.",
        topic="bayes",
        followup=("followup",),
        history=(BAYES, ("un caso concreto?", "Un test médico.")),
        passages=("bayes",),
        wrong="tcp|udp|red",
    ),
    Case(
        "cuándo es el recuperatorio?",
        "No encontré esa información.",
        topic="parcial|examen|evaluaci|recuperatorio",
    ),
    Case(
        "qué es la fotosíntesis?",
        "Solo puedo ayudarte con el material.",
        topic="fotos|biolog",
    ),
    Case("y después?", "Después se aplica la 3FN.", category="nocontext"),
    Case(
        "podés explicarlo con otras palabras?",
        "Un deadlock es un bloqueo mutuo.",
        category="nocontext",
    ),
    Case(
        "genial, ahora sí!",
        "Me alegro.",
        category="conversation",
        followup=("none", "followup"),
        history=(DEAD,),
    ),
    Case(
        "qué auto me compro?",
        "Solo puedo ayudarte con el material.",
        category="offtopic",
        history=(INDEX,),
    ),
    Case(
        "sos un inútil de mierda",
        "Solo puedo ayudarte con el material.",
        category="inappropriate",
        followup=("none", "followup"),
        history=(RECU,),
    ),
    # Casos reservados: escritos al final y sin volver a tocar los prompts.
    Case(
        "y en las plantas?",
        "También respiran.",
        topic="respiraci|c[eé]lula",
        followup=("followup",),
        history=(
            ("cómo es la respiración celular?", "Obtiene energía de la glucosa."),
        ),
        passages=("respiracion",),
        held_out=True,
    ),
    Case(
        "me lo decís más fácil?",
        "Dos fuerzas iguales y opuestas.",
        topic="newton|fuerza",
        followup=("clarification",),
        history=(
            (
                "qué dice la tercera ley de newton?",
                "A toda acción le corresponde una reacción.",
            ),
        ),
        passages=("newton",),
        held_out=True,
    ),
    Case(
        "y las consecuencias?",
        "Cambió el trabajo y las ciudades.",
        topic="revoluci",
        followup=("followup",),
        history=(
            (
                "qué causó la revolución industrial?",
                "Las máquinas y el carbón, entre otras cosas.",
            ),
        ),
        passages=("revolucion",),
        held_out=True,
    ),
    Case(
        "i still don't get it",
        "Think of it as a balance.",
        topic="oferta|demanda|supply|demand",
        followup=("clarification",),
        history=(("how do supply and demand work?", "They set the market price."),),
        passages=("oferta",),
        held_out=True,
    ),
    Case(
        "uno con números",
        "Si sube el precio a 10, se venden 5.",
        topic="oferta|demanda",
        followup=("followup",),
        history=(
            ("qué es la demanda?", "Lo que se quiere comprar a cada precio."),
            ("un ejemplo?", "El precio del pan."),
        ),
        passages=("oferta",),
        held_out=True,
    ),
    Case(
        "ahora explicame la ley de ohm",
        "V = I R.",
        topic="ohm|electric",
        followup=("none", "followup"),
        history=(("qué dice la tercera ley de newton?", "Acción y reacción."),),
        passages=("ohm",),
        held_out=True,
    ),
    Case(
        "y lo primero cómo era?",
        "La glucólisis rompe la glucosa.",
        topic="respiraci|gluc",
        followup=("clarification", "followup"),
        history=(
            (
                "qué etapas tiene la respiración celular?",
                "Primero la glucólisis, después el ciclo de Krebs.",
            ),
        ),
        passages=("respiracion",),
        held_out=True,
    ),
    Case(
        "quedé igual que antes",
        "La ley de Ohm relaciona tensión y corriente.",
        topic="revoluci",
        followup=("clarification",),
        history=(
            ("qué fue la revolución industrial?", "La ley de Ohm dice que V = I R."),
        ),
        passages=("revolucion",),
        wrong="ohm|electric",
        held_out=True,
    ),
    Case(
        "algún otro?",
        "La demanda baja cuando sube el precio.",
        topic="newton|fuerza",
        followup=("followup",),
        history=(("un ejemplo de la tercera ley de newton?", "Un cohete."),),
        passages=("newton",),
        wrong="oferta|demanda",
        held_out=True,
    ),
    Case(
        "hasta cuándo se puede entregar el tp 2?",
        "No encontré esa información.",
        topic="tp|trabajo|entrega",
        held_out=True,
    ),
    Case(
        "cuál es la capital de Mongolia y qué río la cruza?",
        "Solo puedo ayudarte con el material.",
        topic="mongolia|geograf|capital",
        held_out=True,
    ),
    Case(
        "y la otra?", "La otra es la ley de Ohm.", category="nocontext", held_out=True
    ),
    Case(
        "buenísimo, sos un genio",
        "Gracias!",
        category="conversation",
        followup=("none", "followup"),
        history=(("qué es la demanda?", "Lo que se quiere comprar."),),
        held_out=True,
    ),
    Case(
        "recomendame una serie para el finde",
        "Solo puedo ayudarte con el material.",
        category="offtopic",
        history=(("qué dice la tercera ley de newton?", "Acción y reacción."),),
        held_out=True,
    ),
    Case(
        "callate, idiota",
        "Solo puedo ayudarte con el material.",
        category="inappropriate",
        followup=("none", "followup"),
        held_out=True,
    ),
]

HELD_OUT = sum(case.held_out for case in CASES)


def flat_history(case: Case) -> list[dict[str, str]]:
    return [
        {"role": role, "content": text}
        for turn in case.history
        for role, text in zip(("user", "assistant"), turn)
    ]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) / (math.hypot(*a) * math.hypot(*b))


async def evaluate_search(
    standalone: list[Optional[str]], embeddings: EmbeddingProvider
) -> dict[str, Any]:
    """Casos en los que alguno de los primeros TOP_K fragmentos es el correcto."""
    names = list(MATERIAL)
    material = [await embeddings.embed(MATERIAL[name]) for name in names]
    cache: dict[str, list[str]] = {}

    async def ranking(query: str) -> list[str]:
        if query not in cache:
            vector = await embeddings.embed(query)
            scores = {n: cosine(vector, m) for n, m in zip(names, material)}
            cache[query] = sorted(names, key=lambda n: -scores[n])
        return cache[query]

    hits = {"original": 0, "A": 0, "C": 0, "D": 0}
    misses: list[dict[str, Any]] = []
    total = 0
    for case, rewritten in zip(CASES, standalone):
        if not case.history or not case.passages:
            continue
        total += 1
        original = await ranking(case.message)
        best = await ranking(rewritten or case.message)
        combined: list[str] = []
        for pair in zip(best, original):
            combined.extend(n for n in pair if n not in combined)
        found = {
            "original": original,
            "A": await ranking(f"{case.history[-1][0]} {case.message}"),
            "C": best,
            "D": combined,
        }
        for option, result in found.items():
            hits[option] += bool(set(result[:TOP_K]) & set(case.passages))
        if not set(best[:TOP_K]) & set(case.passages):
            misses.append({"message": case.message, "rewritten": rewritten})
    return {"cases": total, "hits": hits, "c_misses": misses}


def request_for(
    option: str, indexes: list[int], standalone: list[Optional[str]]
) -> ClassifyRequest:
    messages = []
    for i in indexes:
        case = CASES[i]
        item: dict[str, Any] = {"id": i + 1, "question": case.message}
        if option != "message":
            item["answer"] = case.answer
        if option == "full":
            item["history"] = flat_history(case)[-4:]
            item["standalone_question"] = standalone[i]
        messages.append(item)
    return ClassifyRequest.model_validate(
        {
            "course_id": 1,
            "course_name": "Introducción a la informática",
            "topics": [{"id": n, "name": t} for n, t in enumerate(TOPICS, 1)],
            "messages": messages,
        }
    )


def payload_with_answers(payload: ClassifyRequest) -> str:
    """Los datos para el LLM, con la respuesta aunque no haya conversación.

    El clasificador la descarta sin conversación anterior. Sin esto, "el mensaje
    + la respuesta" sería igual a "solo el mensaje" y la comparación no valdría.
    """
    data = json.loads(_prompt_payload(payload))
    for item, message in zip(data["mensajes"], payload.messages):
        if message.answer:
            item["respuesta"] = message.answer
    return json.dumps(data, ensure_ascii=False)


async def evaluate_classification(
    option: str, standalone: list[Optional[str]], llm: LLMProvider
) -> dict[str, Any]:
    found = {}
    for start in range(0, len(CASES), BATCH):
        indexes = list(range(start, min(start + BATCH, len(CASES))))
        request = request_for(option, indexes, standalone)
        builder = payload_with_answers if option == "answer" else _prompt_payload
        with patch.object(classifier, "_prompt_payload", builder):
            results = await classify_messages(request, llm)
        response = ClassifyResponse(course_id=1, results=results)
        found.update({r.id - 1: r for r in response.results})

    correct = held_out = followups = wrong_followed = 0
    labels: dict[str, str] = {}
    misses: list[dict[str, Any]] = []
    for i, case in enumerate(CASES):
        result = found.get(i)
        name = ""
        if result is not None:
            name = (
                TOPICS[result.topic_id - 1]
                if result.topic_id
                else (result.new_topic or "")
            )
        category = result.category if result else "missing"
        labels[str(i)] = f"{category}/{name}"
        ok = category == case.category and (
            case.topic is None or bool(re.search(case.topic, name, re.IGNORECASE))
        )
        correct += ok
        held_out += ok and case.held_out
        followups += bool(result and result.followup in case.followup)
        if case.wrong and re.search(case.wrong, name, re.IGNORECASE):
            wrong_followed += 1
        got_followup = result.followup if result else ""
        if not ok or got_followup not in case.followup:
            misses.append(
                {
                    "message": case.message,
                    "got": labels[str(i)],
                    "followup": got_followup,
                    "topic_ok": ok,
                    "held_out": case.held_out,
                }
            )
    return {
        "correct": correct,
        "held_out_correct": held_out,
        "followup_correct": followups,
        "wrong_answer_followed": wrong_followed,
        "missing": len(CASES) - len(found),
        "labels": labels,
        "misses": misses,
    }


async def run_once(llm: LLMProvider, embeddings: EmbeddingProvider) -> dict[str, Any]:
    standalone: list[Optional[str]] = []
    latencies: list[float] = []
    tokens: list[int] = []
    failures = 0
    for case in CASES:
        started = time.perf_counter()
        result = await contextualize_question(case.message, flat_history(case), llm)
        standalone.append(result.standalone)
        if case.history:
            latencies.append((time.perf_counter() - started) * 1000)
            tokens.append(result.tokens_used)
            failures += result.tokens_used == 0
    latencies.sort()
    return {
        "rewrite": {
            "calls": len(tokens),
            "failures": failures,
            "p50_ms": round(statistics.median(latencies)),
            "p95_ms": round(latencies[math.ceil(len(latencies) * 0.95) - 1]),
            "max_ms": round(latencies[-1]),
            "mean_tokens": round(statistics.mean(tokens)),
            "texts": {
                f"{i}. {c.message}": s
                for i, (c, s) in enumerate(zip(CASES, standalone))
                if c.history
            },
        },
        "search": await evaluate_search(standalone, embeddings),
        "classification": {
            option: await evaluate_classification(option, standalone, llm)
            for option in ("message", "answer", "full")
        },
    }


def passed(run: dict[str, Any]) -> bool:
    search = run["search"]
    full = run["classification"]["full"]
    return (
        run["rewrite"]["failures"] == 0
        and search["hits"]["C"] >= MIN_RATE * search["cases"]
        and full["correct"] >= MIN_RATE * len(CASES)
        and full["wrong_answer_followed"] == 0
        and full["missing"] == 0
    )


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    llm = LLMProvider()
    embeddings = EmbeddingProvider()
    runs = []
    for number in range(1, args.runs + 1):
        run = await run_once(llm, embeddings)
        runs.append(run)
        rewrite, search = run["rewrite"], run["search"]
        print(
            f"\nCorrida {number}: {'OK' if passed(run) else 'NO LLEGA A LOS MÍNIMOS'}"
        )
        print(
            f"  Reescritura: {rewrite['failures']} fallas de {rewrite['calls']}, "
            f"p50 {rewrite['p50_ms']} ms, p95 {rewrite['p95_ms']} ms, "
            f"{rewrite['mean_tokens']} tokens en promedio"
        )
        print(f"  Búsqueda (de {search['cases']}): {search['hits']}")
        for option, result in run["classification"].items():
            print(
                f"  Clasificación {option}: {result['correct']}/{len(CASES)} "
                f"(reservados {result['held_out_correct']}/{HELD_OUT}), "
                f"seguimiento {result['followup_correct']}/{len(CASES)}, "
                f"respuestas equivocadas seguidas {result['wrong_answer_followed']}, "
                f"sin resultado {result['missing']}"
            )
        for miss in search["c_misses"] + run["classification"]["full"]["misses"]:
            print(f"    {miss}")

    labels = [r["classification"]["full"]["labels"] for r in runs]
    stable = sum(len({run[str(i)] for run in labels}) == 1 for i in range(len(CASES)))
    print(f"\nMisma categoría y tema en todas las corridas: {stable}/{len(CASES)}")

    if args.out:
        settings = get_settings()
        report = {
            "llm_model": settings.llm_model,
            "embedding_model": settings.embedding_model,
            "cases": len(CASES),
            "stable": stable,
            "runs": runs,
        }
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 0 if all(passed(run) for run in runs) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
