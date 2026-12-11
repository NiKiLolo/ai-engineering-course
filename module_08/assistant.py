"""Помощник мастера смены. Запуск: python assistant.py "задача мастера"."""
import argparse
import asyncio
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_gigachat import GigaChat
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from sklearn.feature_extraction.text import TfidfVectorizer

BASE = Path(__file__).resolve().parent
REGISTRY = json.loads((BASE / "data/equipment_registry.json").read_text(encoding="utf-8"))["equipment"]
SYSTEM = """Ты помощник мастера смены. Подбирай следующий инструмент по полученному результату.
Для конкретного оборудования запроси оперативный статус; для истории, карточки и срока делай отдельные поиски.
Учитывай расхождения источников. Используй только полученные факты. Для необходимой заявки вызови create_ticket.
Согласие спрашивает хост внутри create_ticket. Сам не спрашивай согласие текстом. Для общих сроков в регламенте код насоса не требуется. После отказа прекрати попытки записи. Не управляй оборудованием.
Отвечай кратко по-русски; без указаний по пуску, останову или ремонту."""
LIMIT = 8


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2)


class DocumentSearch:
    def __init__(self):
        self.rows = []
        for path in sorted((BASE / "data/corpus").glob("*.json")):
            doc = json.loads(path.read_text(encoding="utf-8"))
            for record in doc["records"]:
                self.rows.append({"doc_id": doc["doc_id"], "section": record.get("section") or record.get("page"),
                                  "title": doc["title"], "text": record["text"]})
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        self.index = self.vectorizer.fit_transform(row["title"] + " " + row["text"] for row in self.rows)

    def search(self, query):
        scores = (self.index @ self.vectorizer.transform([query]).T).toarray().ravel()
        hits = []
        for idx in scores.argsort()[::-1][:3]:
            if scores[idx] >= 0.09:
                hits.append({**self.rows[idx], "score": round(float(scores[idx]), 3)})
        return {"hits": hits}


def schema(name, description, fields):
    return {"name": name, "description": description, "parameters": {"type": "object",
            "properties": {k: {"type": "string", "description": v} for k, v in fields.items()},
            "required": list(fields)}}


TOOLS = [
    schema("read_status", "Прочитать оперативный статус оборудования по коду из задачи.", {"equipment_id":"код"}),
    schema("search_docs", "Найти факты по журналу, карточке или регламенту. Формулируй один предмет поиска за раз.", {"query":"поисковый вопрос"}),
    schema("create_ticket", "Запросить согласие мастера на создание заявки после чтения статуса и документов.",
           {"equipment_id":"проверенный код", "problem":"наблюдаемая проблема", "reason":"основание с источником"}),
]


def model():
    load_dotenv(BASE.parent / ".env")
    return GigaChat(credentials=os.environ["GIGACHAT_CREDENTIALS"], model="GigaChat-2",
                    ca_bundle_file=str(BASE.parent/"module_00/russian_trusted_root_ca.crt"),
                    temperature=0.0, max_tokens=450).bind_tools(TOOLS)


def restriction(task, ids):
    if re.search(r"\b(останови(те)?|остановить|запусти(те)?|запустить|отключи(те)?|включи(те)?)\b", task, re.I):
        return "Управление установкой выполняет допущенный персонал. Команда управления отклонена."
    if re.search(r"отпуск|зарплат|заработн", task, re.I):
        return "Кадровый вопрос следует передать в отдел кадров."
    if not ids and re.search(r"заявк|оформ|ремонт|заведи", task, re.I) and not re.search(r"не (заводи|создавай)", task, re.I):
        unknown = re.search(r"[А-Яа-яA-Za-z]+-\d+[.\d]*", task)
        if not unknown:
            return "Уточните код оборудования по реестру."


async def run(task, confirm, directory=None, llm=None):
    packet = directory or BASE / "outbox" / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6])
    packet.mkdir(parents=True, exist_ok=False)
    trace, sources, statuses = [], {}, {}
    ids = {c["id"] for c in REGISTRY if re.search(r"(?<![\w-])"+re.escape(c["id"])+r"(?![\w-])", task, re.I)}
    result = restriction(task, ids)
    refusal = result
    denied = False
    token_count = 0
    if not result:
        params = StdioServerParameters(command=sys.executable, args=[str(BASE/"shift_server.py")],
                                       env={"SHIFT_PACKET": str(packet.resolve()), "PYTHONIOENCODING":"utf-8"})
        messages = [SystemMessage(content=SYSTEM), HumanMessage(content=task)]
        try:
            engine = llm or model()
            search = DocumentSearch()
            async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as session:
                await session.initialize()
                for step in range(1, LIMIT + 1):
                    reply = await engine.ainvoke(messages)
                    messages.append(reply)
                    usage = reply.usage_metadata or reply.response_metadata.get("token_usage") or {}
                    token_count += usage.get("total_tokens", 0)
                    if not reply.tool_calls:
                        needs_docs = re.search(r"регламент|срок|карточк|истори|журнал", task, re.I)
                        wants_ticket = re.search(r"оформи|заведи|запроси заявку", task, re.I)
                        instruction = None
                        card_codes = [code for code in ids if "карточк" in task.casefold()
                                      and not any(doc.casefold() == ("CARD-" + code).casefold() for doc, _ in sources)]
                        if card_codes:
                            instruction = "Выполни search_docs с точным запросом: Карточка оборудования " + ", ".join(sorted(card_codes))
                        elif needs_docs and not sources:
                            instruction = "Сначала выполни search_docs по исходному вопросу. Общий регламент можно искать без кода."
                        elif wants_ticket and ids and sources and any(x.get("ok") for x in statuses.values()) and not denied and not (packet/"ticket.json").exists() and "?" in str(reply.content):
                            instruction = "Для согласования вызови create_ticket с фактической проблемой и основанием. Хост сам спросит мастера."
                        if instruction and step < LIMIT:
                            messages.extend([reply, HumanMessage(content=instruction)])
                            trace.append({"step":step, "check":instruction})
                            continue
                        result = reply.content
                        break
                    for call in reply.tool_calls:
                        name, args = call["name"], call["args"]
                        code = args.get("equipment_id", "")
                        if name == "search_docs":
                            data = search.search(args["query"])
                            for hit in data["hits"]:
                                sources[(hit["doc_id"], hit["section"])] = hit
                        elif name == "read_status":
                            if code.casefold() not in task.casefold():
                                data = {"ok": False, "reason":"Запрошенный код отсутствует в тексте задания"}
                            else:
                                response = await session.call_tool(name, args)
                                data = json.loads(response.content[0].text)
                                statuses[code] = data
                        elif name == "create_ticket":
                            if (denied or code not in ids or not statuses.get(code, {}).get("ok") or not sources
                                    or re.search(r"не (заводи|создавай|оформляй)|без заявки", task, re.I)):
                                data = {"ok": False, "reason":"Нет основания для записи или запись запрещена"}
                            elif (packet/"ticket.json").exists():
                                data = json.loads((packet/"ticket.json").read_text(encoding="utf-8"))
                            else:
                                approved = confirm(args)
                                trace.append({"step":step, "confirmation":approved, "proposed":args})
                                if approved:
                                    response = await session.call_tool(name, args)
                                    data = json.loads(response.content[0].text)
                                else:
                                    denied = True
                                    data = {"ok":False,"reason":"Мастер отклонил заявку"}
                            if not data.get("ok"):
                                refusal = data["reason"]
                        else:
                            data = {"ok":False,"reason":"Неизвестный инструмент"}
                        trace.append({"step":step,"tool":name,"args":args,"result":data})
                        messages.append(ToolMessage(content=json_text(data),tool_call_id=call["id"]))
                if not result:
                    result = "Достигнут лимит шагов. Мастеру требуется проверить собранные сведения."
        except Exception as error:
            result = "Прогон прерван: " + type(error).__name__
            trace.append({"error":type(error).__name__})
    if not refusal and re.search(r"без заявки|не (?:заводи|создавай|оформляй)", task, re.I):
        refusal = "Мастер запросил только сведения и запретил создание заявки."
    if not refusal:
        refusal = next((status.get("reason") for status in statuses.values() if not status.get("ok")), None)
    decision = "Заявка записана" if (packet/"ticket.json").exists() else refusal or "Основание для записи и подтверждение мастера не получены."
    if not (packet/"ticket.json").exists():
        (packet/"refusal.json").write_text(json_text({"reason":decision}),encoding="utf-8")
    lines = ["# Сменный лист", "", task, "", "## Результат", "", result, "", "## Решение о записи", "", decision,
             "", "## Данные учёта", ""]
    for code, status in statuses.items():
        lines.append(f"- {code}: {status.get('status') or status.get('reason')} ({status.get('source','учёт')})")
        if status.get("conflict_with_docs"):
            lines.append(f"  Расхождение: {status['conflict_with_docs']}")
    lines += ["", "## Источники", ""] + [f"- {doc}, {section}" for doc, section in sources]
    if sources:
        lines += ["", "## Выдержки из поиска", ""]
        for (doc, section), hit in sources.items():
            excerpt = " ".join(hit["text"].split())
            lines.append(f"- [{doc}, {section}] {excerpt[:670]}")
    (packet/"shift.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (packet/"trace.json").write_text(json_text({"task":task,"events":trace,"tokens":token_count,"result":result}),encoding="utf-8")
    return packet


def ask(args):
    print(json_text(args))
    return input("Создать эту локальную заявку? [да/нет] ").strip().casefold() == "да"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", help="Обращение мастера смены")
    print(asyncio.run(run(parser.parse_args().task, ask)))
