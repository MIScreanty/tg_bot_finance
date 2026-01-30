# PJ Simple (services)

Readable structure:
- `bot.py` — Хэндлеры и точка входа 
- `services/` — основной функционал

## Локальный запуск
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env
# установить значение TELEGRAM_BOT_TOKEN
export $(cat .env | xargs)  # Windows PowerShell: setx TELEGRAM_BOT_TOKEN "..."

python bot.py
```

## Docker
```bash
cp .env.example .env
# установить TELEGRAM_BOT_TOKEN в .env
docker compose up --build
```
