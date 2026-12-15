#!/usr/bin/env bash
#
# Deploy do serviço de IA em produção: cd /var/www/kontaty-ai && ./deploy.sh
#
# Nada aqui mexe no Laravel. Se o serviço não subir, o Laravel continua no
# caminho antigo (flags off ou disjuntor), então um deploy ruim não derruba o
# atendimento: só deixa o serviço novo fora.
set -euo pipefail
cd "$(dirname "$0")"

COMPOSE="docker compose -f docker-compose.prod.yml"

for f in .env .env.postgres; do
    if [ ! -f "$f" ]; then
        echo "!! Falta $f (veja .env.example). Nada foi alterado."
        exit 1
    fi
done

echo "==> Código"
git pull origin main

echo "==> Imagem"
$COMPOSE build kontaty-ai

echo "==> Banco (Postgres sobe antes das migrações)"
# --wait: só segue com o Postgres saudável (no primeiro deploy ele leva alguns
# segundos criando o banco e recusa conexão).
$COMPOSE up -d --wait kontaty-ai-postgres
$COMPOSE up -d kontaty-qdrant
$COMPOSE run --rm --no-deps kontaty-ai alembic upgrade head

echo "==> Serviço"
$COMPOSE up -d kontaty-ai retention

echo "==> Conferindo /health/ready"
for _ in $(seq 1 30); do
    if curl -fsS --max-time 2 http://127.0.0.1:8095/health/ready >/dev/null 2>&1; then
        curl -sS http://127.0.0.1:8095/health/ready
        echo
        echo "==> Pronto."
        exit 0
    fi
    sleep 2
done

echo "!! O serviço não ficou pronto em 60 s. Veja: $COMPOSE logs --tail=100 kontaty-ai"
exit 1
