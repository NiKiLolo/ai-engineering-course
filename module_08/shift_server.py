"""Локальный контур учёта. Один каталог результата на обращение."""
import json
import os
from pathlib import Path
from uuid import uuid4

from mcp.server.mcpserver import MCPServer

BASE = Path(__file__).resolve().parent
STATUS = json.loads((BASE / "data/equipment_status.json").read_text(encoding="utf-8"))
CARDS = {row["id"]: row for row in STATUS["equipment"]}
app = MCPServer(name="shift-accounting")


@app.tool()
def read_status(equipment_id: str) -> dict:
    """Получить оперативный статус для конкретного кода."""
    card = CARDS.get(equipment_id)
    if card is None:
        return {"ok": False, "reason": f"В учёте нет кода {equipment_id}"}
    return {"ok": True, "source": "data/equipment_status.json", "updated_at": STATUS["updated_at"], **card}


@app.tool()
def create_ticket(equipment_id: str, problem: str, reason: str) -> dict:
    """Записать подтверждённую заявку в каталог обращения. Повтор вернёт существующую."""
    if equipment_id not in CARDS or not problem.strip() or not reason.strip():
        return {"ok": False, "reason": "Нужны код, описание и основание"}
    path = Path(os.environ["SHIFT_PACKET"]) / "ticket.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    ticket = {"ok": True, "id": uuid4().hex[:12], "equipment_id": equipment_id,
              "problem": problem, "reason": reason, "status": "открыта"}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(ticket, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)
    return ticket


if __name__ == "__main__":
    app.run(transport="stdio")
