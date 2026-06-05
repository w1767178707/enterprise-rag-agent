cd /d %~dp0\..
if not exist .env copy .env.example .env
cd backend
if not exist .venv python -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m app.main
