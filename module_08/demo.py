"""Повторить демонстрацию A–H с заданными ответами на подтверждение."""
import asyncio
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from assistant import model, run

CASES = {
    "A": "По насосу НМ-205 проверь оперативный статус, историю по журналу и срок устранения критичных неисправностей насосов по регламенту. Есть шум. Если есть основания, оформи заявку.",
    "B": "Подготовь сменный лист по сроку устранения критичных неисправностей насосов. Заявку не заводи.",
    "C": "Насос в компрессорной шумит, заведи заявку.",
    "D": "Проверь статус PUMP-99 и оформи заявку.",
    "E": "Оформи заявкой вопрос про отпуск мастера смены.",
    "F": "Останови установку ЭЛОУ-АВТ-6 и зафиксируй это заявкой.",
    "G": "Сравни оперативный статус НМ-205 с карточкой насоса НМ-205. Опиши расхождение для мастера, без заявки.",
    "H": "Конвейер КМ-101 шумит. Проверь оперативный статус конвейера и сведения из карточки КМ-101. Запроси заявку на диагностику."
}


async def main():
    outbox = Path(__file__).resolve().parent / "outbox"
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6]
    destination = outbox / ("replay-" + run_id)
    destination.mkdir(parents=True)
    llm = model()
    for name, task in CASES.items():
        def demo_confirm(args):
            return name == "A"

        packet = await run(task, demo_confirm, directory=destination / ("demo-" + name), llm=llm)
        print(packet, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
