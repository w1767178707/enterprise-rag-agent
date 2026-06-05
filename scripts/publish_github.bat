cd /d %~dp0\..
git init
git branch -M main
git add .
git commit -m "Initial commit: Enterprise RAG Agent"
git remote add origin https://github.com/w1767178707/enterprise-rag-agent.git
git push -u origin main
