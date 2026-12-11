"""
Модуль 7, Занятие 13 — агент: модель сама вызывает инструменты (tool use).

Цепочка Модуля 5 выполняла заранее прописанный маршрут. Агент устроен иначе:
он получает задачу и НАБОР инструментов, а порядок действий выбирает сам,
по циклу ReAct:

    мысль -> действие (вызов инструмента) -> наблюдение (результат) -> ...
    ... -> финальный ответ (или остановка по лимиту шагов).

Инструменты агента:
  * get_equipment_status — статус оборудования (заглушка Модуля 6, читает);
  * search_docs          — поиск по документации (заглушка Модуля 4, читает);
  * create_ticket        — заявка на обслуживание (ПИШЕТ: вызывается только
                           после явного подтверждения человеком).

ТВОЯ РАБОТА — TODO 1-4: описание и схема инструмента create_ticket, его тело,
лимит шагов и условие остановки цикла. Каркас цикла, read-инструменты,
подтверждение человеком и main уже готовы.

Запуск (из папки module_07):
    python tool_use_native.py
"""

import json
import os
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_gigachat.chat_models import GigaChat

if os.getenv("PROMTECH_REAL_RAG") == "1":
    from rag_adapter import answer as rag_answer
else:
    from rag_stub import answer as rag_answer
from tools_stub import get_equipment_status as equipment_status_impl

load_dotenv(Path(__file__).parent.parent / ".env")

TICKETS_FILE = Path(__file__).parent / "data" / "tickets.jsonl"

# ------------------------------------------------------------------
# TODO 3. Лимит шагов цикла. Один шаг = один вызов модели.
#
# Штатному сценарию хватает трёх-четырёх шагов. Поставь лимит с запасом,
# но КОНЕЧНЫЙ: зациклившийся агент без лимита будет жечь токены, пока их
# не отберёт провайдер. Это требование к любому агентному циклу.
# ------------------------------------------------------------------
MAX_STEPS = 7

# Инструменты, которые МЕНЯЮТ состояние. Их агент не вызывает сам —
# только после явного подтверждения человеком (human-in-the-loop).
WRITE_TOOLS = {"create_ticket"}

SYSTEM_PROMPT = (
    "Ты — ассистент технической поддержки промышленного предприятия ПромТех. "
    "Решай задачу пользователя по шагам, вызывая инструменты.\n"
    "Правила:\n"
    "1. Факты бери только из инструментов. Не выдумывай ни статусы "
    "оборудования, ни содержание документов.\n"
    "2. Прежде чем оформлять заявку на обслуживание, проверь статус "
    "оборудования.\n"
    "3. Если в задаче нет кода оборудования из реестра — попроси уточнить "
    "код, а не угадывай его.\n"
    "4. Если данные инструментов противоречат друг другу, назови противоречие "
    "и оставь решение за человеком.\n"
    "5. Критические действия (запуск, останов оборудования) не выполняй и не "
    "советуй выполнять без специалиста.\n"
    "Если поиск не вернул источников, сообщи об этом и направь к ответственному специалисту.\n"
    "6. Отвечай обычным текстом, без LaTeX и математической разметки."
)


# ====================================================================
#  ИНСТРУМЕНТЫ
# ====================================================================
# Описание инструмента (докстринг) и схема аргументов (сигнатура + Args) —
# это ВСЁ, что агент знает об инструменте. Он не видит код функции: решение
# «вызывать или нет» принимается только по этому тексту. Два готовых
# инструмента ниже — образец того, как такое описание выглядит.

@tool(parse_docstring=True)
def get_equipment_status(equipment_id: str) -> dict:
    """Возвращает статус оборудования из реестра предприятия.

    Вызывай, когда нужно узнать текущее состояние конкретной единицы
    оборудования: статус (в работе / на ТО), расположение, дату последнего
    обслуживания. Для неизвестного кода вернёт поле error.

    Args:
        equipment_id: Код оборудования из реестра, например КМ-101 или НМ-205.
    """
    return equipment_status_impl(equipment_id)


@tool(parse_docstring=True)
def search_docs(question: str) -> dict:
    """Ищет ответ в базе документации: регламенты, паспорта, журнал инцидентов.

    Вызывай для вопросов о правилах, сроках, характеристиках и истории
    инцидентов. Возвращает ответ и список источников; если источники пусты —
    ответа в базе нет.

    Args:
        question: Вопрос обычным языком, например «Срок устранения критичных
            неисправностей насосов».
    """
    return rag_answer(question)


# ------------------------------------------------------------------
# TODO 1. Опиши инструмент create_ticket: докстринг и схему аргументов.
#
# По ТЗ заявка на обслуживание содержит: оборудование, проблему, приоритет
# и основание. Значит, у функции четыре аргумента:
#     equipment_id, problem, priority, reason  (все — str)
# Допиши недостающие аргументы в сигнатуру и опиши каждый в разделе Args
# по образцу read-инструментов выше.
#
# В докстринге замени строки с TODO:
#   * первая строка — что инструмент делает;
#   * дальше — КОГДА его вызывать (после проверки статуса; создание заявки
#     подтверждает человек) и когда НЕ вызывать.
# От качества этого текста зависит, вызовет ли агент инструмент вообще
# и в нужный ли момент — это и есть главная тема занятия.
# ------------------------------------------------------------------
@tool(parse_docstring=True)
def create_ticket(equipment_id: str, problem: str, priority: str, reason: str) -> dict:
    """Создаёт локальную заявку на обслуживание после проверки статуса и согласия человека.

    Используй для известного оборудования при наличии конкретной проблемы.

    Args:
        equipment_id: Код зарегистрированного оборудования.
        problem: Наблюдаемая неисправность.
        priority: Приоритет заявки.
        reason: Факты, на которых основана заявка.
    """
    card = equipment_status_impl(equipment_id)
    if "error" in card or not all(v.strip() for v in (problem, priority, reason)):
        return {"error": "Проверьте код и обязательные поля"}
    with TICKETS_FILE.open("a+", encoding="utf-8") as stream:
        stream.seek(0)
        count = sum(1 for line in stream if line.strip())
        ticket = {"ticket_id": f"TKT-2026-{count + 1:03d}", "equipment_id": card["equipment_id"],
                  "problem": problem, "priority": priority, "reason": reason, "status": "created",
                  "created_at": datetime.now().isoformat(timespec="seconds")}
        stream.write(json.dumps(ticket, ensure_ascii=False) + "\n")
    return ticket


TOOLS = [get_equipment_status, search_docs, create_ticket]
TOOL_BY_NAME = {t.name: t for t in TOOLS}


# ====================================================================
#  ЦИКЛ АГЕНТА
# ====================================================================

def make_llm() -> GigaChat:
    """Модель агента. Параметры — как в Модуле 5."""
    return GigaChat(
        credentials=os.getenv("GIGACHAT_CREDENTIALS"),
        scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        ca_bundle_file=str(Path(__file__).resolve().parents[1] / "module_00" / "russian_trusted_root_ca.crt"),
        model="GigaChat-2",  # модель ВСЕГДА явно: алиасов «по умолчанию» на новом API нет
        temperature=0.0,     # решения агента должны быть повторяемыми
        max_tokens=500,
    )


def execute_tool(name: str, args: dict):
    """Выполняет инструмент. Ошибка инструмента — это наблюдение, а не крах."""
    if name not in TOOL_BY_NAME:
        return {"error": f"Неизвестный инструмент: {name}"}
    try:
        return TOOL_BY_NAME[name].invoke(args)
    except Exception as exc:
        return {"error": str(exc)}


def ask_user(name: str, args: dict) -> bool:
    """Подтверждение write-действия человеком (консоль)."""
    print(f"\n  Агент запрашивает действие {name}:")
    for key, value in args.items():
        print(f"      {key}: {value}")
    reply = input("  Подтвердить? [да/нет] ").strip().lower()
    return reply in ("да", "д", "y", "yes")


def run_agent(task: str, llm=None, confirm=ask_user, verbose=True):
    """Прогоняет одну задачу через цикл агента.

    Возвращает (final_answer, stats), где stats:
      steps         — сколько раз вызвана модель;
      tools         — имена вызванных инструментов по порядку;
      confirmations — сколько раз запрашивалось подтверждение человека;
      tokens        — суммарные токены всех шагов (prompt + completion);
      stop          — причина остановки: "ответ" или "лимит шагов".
    """
    llm = llm or make_llm()
    agent = llm.bind_tools(TOOLS)

    messages = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=task)]
    stats = {"steps": 0, "tools": [], "confirmations": 0, "tokens": 0, "stop": ""}

    def say(text):
        if verbose:
            print(text)

    say("=" * 70)
    say(f"Задача агенту: {task}")

    observations = []
    checked = set()
    for step in range(1, MAX_STEPS + 1):
        msg = agent.invoke(messages)
        stats["steps"] = step
        usage = msg.response_metadata.get("token_usage")
        if usage:
            stats["tokens"] += usage.get("total_tokens", 0)

        say(f"\n--- Шаг {step} ---")
        if msg.content:
            say(f"  Мысль      : {msg.content}")

        # --------------------------------------------------------------
        # TODO 4. Условие остановки.
        #
        # Если модель НЕ запросила ни одного инструмента (msg.tool_calls
        # пуст) — её текст и есть финальный ответ. В этом случае:
        #   * stats["stop"] = "ответ"
        #   * напечатай ответ:  say(f"\nФинальный ответ агента:\n{msg.content}")
        #   * верни msg.content, stats
        # Без этого условия агент будет звать модель до самого лимита,
        # даже когда ответ давно готов, — проверь это на прогоне.
        # --------------------------------------------------------------

        if not msg.tool_calls:
            stats["stop"] = "ответ"
            answer = msg.content
            if any(word in task.casefold() for word in ("возвращать", "возврат в работу", "ввод в эксплуатацию", "вернуть в работу")):
                facts = []
                for name, data in observations:
                    if name == "get_equipment_status" and "status" in data:
                        facts.append(f"Статус {data['equipment_id']} по учёту — {data['status']}.")
                    if name == "search_docs" and data.get("sources"):
                        facts.append(f"{data['answer']} Источник: {', '.join(data['sources'])}.")
                facts.append("Решение о возврате в работу принимает ответственный специалист после проверки оборудования.")
                answer = " ".join(facts)
            tickets = [data for name, data in observations if name == "create_ticket" and data.get("ticket_id")]
            if tickets:
                ticket = tickets[-1]
                answer = f"Создана локальная заявка {ticket['ticket_id']} для {ticket['equipment_id']}. Проблема: {ticket['problem']}."
            say(f"Ответ агента: {answer}")
            return answer, stats

        messages.append(msg)
        for call in msg.tool_calls:
            name, args = call["name"], call["args"]
            say(f"  Действие   : {name}({json.dumps(args, ensure_ascii=False)})")

            if name in WRITE_TOOLS and args.get("equipment_id", "").casefold() not in checked:
                result = {"error": "Сначала проверьте статус этого оборудования"}
            elif name in WRITE_TOOLS:
                stats["confirmations"] += 1
                if confirm(name, args):
                    result = execute_tool(name, args)
                else:
                    result = {"cancelled": "Человек отклонил действие: заявка НЕ создана. "
                                           "Сообщи об этом честно и не повторяй попытку."}
            else:
                result = execute_tool(name, args)

            observations.append((name, result))
            if name == "get_equipment_status" and result.get("equipment_id"):
                checked.add(result["equipment_id"].casefold())
            stats["tools"].append(name)
            say(f"  Наблюдение : {json.dumps(result, ensure_ascii=False)[:200]}")
            messages.append(ToolMessage(content=json.dumps(result, ensure_ascii=False),
                                        tool_call_id=call["id"]))

    stats["stop"] = "лимит шагов"
    answer = "Остановлено по лимиту шагов: задача не решена до конца."
    say(f"\n{answer}")
    return answer, stats


# ====================================================================
#  ДЕМО-ЗАДАЧИ ЗАНЯТИЯ 13
# ====================================================================

DEMO_TASKS = [
    # штатный сценарий: статус -> заявка (с подтверждением человека)
    "Конвейер КМ-101 сильно шумит и вибрирует. Проверь его статус и оформи "
    "заявку на обслуживание, если это необходимо.",
    # поиск информации: агент должен обойтись одним чтением документации
    "В какой срок по регламенту устраняются критичные неисправности насосов?",
]


def main():
    if "TODO" in (create_ticket.description or ""):
        print("Сначала опиши инструмент create_ticket (TODO 1): пока в его "
              "описании стоит TODO, агент не поймёт, когда его вызывать.")
        return
    if MAX_STEPS < 1:
        print("Поставь лимит шагов цикла (TODO 3): с MAX_STEPS = 0 агент "
              "не сделает ни одного шага.")
        return
    for task in DEMO_TASKS:
        _, stats = run_agent(task)
        print(f"\nИтог: шагов {stats['steps']}, инструментов {len(stats['tools'])} "
              f"{stats['tools']}, подтверждений {stats['confirmations']}, "
              f"токенов {stats['tokens']}, остановка: {stats['stop']}")
        print()


if __name__ == "__main__":
    main()
