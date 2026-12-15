#!/usr/bin/env bash
#
# Primeira instalação do serviço de IA em produção (srv1391764). Roda como root.
# Idempotente: rodar de novo não troca segredo nem estraga o que já existe.
#
#   1) bash instalar-producao.sh chave
#        Cria a chave de leitura do repositório e mostra a parte PÚBLICA, para
#        cadastrar em github.com/ricardopatrickms/wink-crm-ai/settings/keys
#        (Add deploy key, sem "Allow write access").
#   2) bash instalar-producao.sh instalar
#        Clona, gera os segredos (sem imprimir nenhum), sobe o serviço, instala
#        o vhost interno do Apache, indexa os materiais, divide os roteiros e,
#        por último, liga o atendimento novo no Laravel.
#
# Os segredos ficam em /root/kontaty-ai-segredos.env (só root lê). Perder o
# LANGGRAPH_AES_KEY = perder o estado das conversas do motor.
set -euo pipefail

API=/var/www/zaply-backend
AI=/var/www/kontaty-ai
KEY=/root/.ssh/kontaty_ai
SECRETS=/root/kontaty-ai-segredos.env
REPO=git@github.com:ricardopatrickms/wink-crm-ai.git
PUBLIC_VHOST=/etc/apache2/sites-enabled/kontaty-api-le-ssl.conf
PHP=/usr/bin/php8.4
SSH_CMD="ssh -i $KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new"

# Valor de uma variável do .env do Laravel, sem aspas (nunca impresso).
laravel_env() {
    grep -E "^$1=" "$API/.env" | head -1 | cut -d= -f2- | sed -e 's/^"//' -e 's/"$//' -e "s/^'//" -e "s/'$//"
}

chave() {
    if [ ! -f "$KEY" ]; then
        ssh-keygen -q -t ed25519 -N "" -C "deploy kontaty-ai (srv1391764)" -f "$KEY"
    fi
    echo "Cadastre esta chave PÚBLICA como deploy key (somente leitura) do wink-crm-ai:"
    echo
    cat "$KEY.pub"
}

segredos() {
    if [ -f "$SECRETS" ]; then
        return
    fi
    umask 077
    {
        echo "AI_SERVICE_SECRET=$(openssl rand -hex 32)"
        echo "AI_SCOPE_SECRET=$(openssl rand -hex 32)"
        echo "AI_INTERNAL_SECRET=$(openssl rand -hex 32)"
        echo "LANGGRAPH_AES_KEY=$(openssl rand -hex 16)"
        echo "PSEUDONYM_KEY=$(openssl rand -hex 32)"
        echo "QDRANT_API_KEY=$(openssl rand -hex 32)"
        echo "POSTGRES_PASSWORD=$(openssl rand -hex 24)"
    } > "$SECRETS"
    echo "==> Segredos gerados em $SECRETS"
}

instalar() {
    [ -f "$KEY" ] || { echo "!! Rode primeiro: bash $0 chave"; exit 1; }

    echo "==> Código"
    if [ ! -d "$AI/.git" ]; then
        GIT_SSH_COMMAND="$SSH_CMD" git clone "$REPO" "$AI"
        git -C "$AI" config core.sshCommand "$SSH_CMD"
    fi

    segredos
    # shellcheck disable=SC1090
    set -a; . "$SECRETS"; set +a
    GEMINI_API_KEY="$(laravel_env GEMINI_API_KEY)"
    GEMINI_MODEL="$(laravel_env GEMINI_MODEL)"
    [ -n "$GEMINI_API_KEY" ] || { echo "!! GEMINI_API_KEY vazia no .env do Laravel"; exit 1; }

    umask 077
    if [ ! -f "$AI/.env.postgres" ]; then
        printf 'POSTGRES_USER=kontaty_ai\nPOSTGRES_PASSWORD=%s\nPOSTGRES_DB=kontaty_ai\n' "$POSTGRES_PASSWORD" > "$AI/.env.postgres"
    fi
    if [ ! -f "$AI/.env" ]; then
        cat > "$AI/.env" <<EOF
ENVIRONMENT=production
AI_SERVICE_KEYS=k1:$AI_SERVICE_SECRET
AI_SCOPE_SECRET=$AI_SCOPE_SECRET
LARAVEL_URL=http://host.docker.internal:8096
LARAVEL_KEY_ID=p1
LARAVEL_SECRET=$AI_INTERNAL_SECRET
DATABASE_URL=postgresql://kontaty_ai:$POSTGRES_PASSWORD@kontaty-ai-postgres:5432/kontaty_ai
LANGGRAPH_AES_KEY=$LANGGRAPH_AES_KEY
QDRANT_API_KEY=$QDRANT_API_KEY
QDRANT_TIMEOUT=10
QDRANT_COLLECTION=knowledge_ge2_768
EMBEDDING_MODEL=gemini-embedding-2
EMBEDDING_DIMENSIONS=768
RAG_CHUNK_SIZE=500
RAG_CHUNK_OVERLAP=60
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_BASE_URL=https://cloud.langfuse.com
PSEUDONYM_KEY=$PSEUDONYM_KEY
GEMINI_API_KEY=$GEMINI_API_KEY
GEMINI_MODEL=${GEMINI_MODEL:-gemini-3.5-flash-lite}
GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta
GEMINI_TIMEOUT=60
RETENTION_APPLY=false
EOF
    fi
    umask 022

    echo "==> Serviço de IA"
    (cd "$AI" && ./deploy.sh)

    echo "==> Apache: porta interna 172.17.0.1:8096 e /internal fechado no domínio público"
    cp "$API/deploy/apache/kontaty-ai-internal.conf" /etc/apache2/sites-available/
    a2ensite -q kontaty-ai-internal
    if ! grep -q '<Location "/internal">' "$PUBLIC_VHOST"; then
        cp "$PUBLIC_VHOST" "/root/kontaty-api-le-ssl.conf.antes-da-ia"
        # Acrescenta o bloqueio antes do primeiro </VirtualHost> (o do 443).
        awk 'BEGIN{done=0} /<\/VirtualHost>/ && !done {print "    # /internal/ai só pela porta interna (kontaty-ai-internal.conf)."; print "    <Location \"/internal\">"; print "        Require all denied"; print "    </Location>"; done=1} {print}' \
            "/root/kontaty-api-le-ssl.conf.antes-da-ia" > "$PUBLIC_VHOST"
    fi
    if ! apache2ctl configtest; then
        echo "!! Configuração do Apache inválida: voltando o vhost público e desligando o interno."
        [ -f /root/kontaty-api-le-ssl.conf.antes-da-ia ] && cp /root/kontaty-api-le-ssl.conf.antes-da-ia "$PUBLIC_VHOST"
        a2dissite -q kontaty-ai-internal
        exit 1
    fi
    systemctl reload apache2

    # Variáveis do Laravel para falar com o serviço. Só valem para este shell
    # até o passo final: o atendimento continua no caminho atual enquanto o
    # índice e os roteiros são preparados.
    export AI_SERVICE_URL=http://127.0.0.1:8095
    export AI_SERVICE_KEY_ID=k1
    export AI_SERVICE_SECRET
    export AI_SCOPE_SECRET
    export AI_INTERNAL_KEYS="p1:$AI_INTERNAL_SECRET"

    echo "==> Preparando (Gemini, menos de R\$ 0,10): materiais e roteiros"
    cd "$API"
    "$PHP" artisan config:clear
    QUEUE_CONNECTION=sync "$PHP" artisan ai:reindex --all --sync
    QUEUE_CONNECTION=sync "$PHP" artisan ai:context-blocks

    echo "==> Ligando o atendimento novo no Laravel"
    if ! grep -qE '^AI_SERVICE_URL=.+' .env; then
        cp .env "/root/zaply-backend.env.antes-da-ia"
        {
            echo ""
            echo "# Serviço de IA (wink-crm-ai), instalado por instalar-producao.sh"
            echo "AI_SERVICE_URL=$AI_SERVICE_URL"
            echo "AI_SERVICE_KEY_ID=$AI_SERVICE_KEY_ID"
            echo "AI_SERVICE_SECRET=$AI_SERVICE_SECRET"
            echo "AI_SCOPE_SECRET=$AI_SCOPE_SECRET"
            echo "AI_INTERNAL_KEYS=$AI_INTERNAL_KEYS"
        } >> .env
    fi
    "$PHP" artisan config:cache
    systemctl reload php8.4-fpm
    for unit in zaply-queue zaply-queue-whatsapp zaply-queue-whatsapp-reply zaply-queue-prospecting zaply-queue-email; do
        if systemctl cat "$unit" >/dev/null 2>&1; then systemctl restart "$unit"; fi
    done

    echo "==> Conferindo"
    curl -sS http://127.0.0.1:8095/health/ready; echo
    "$PHP" artisan ai:ping
    "$PHP" artisan ai:reindex --status
    echo "==> Pronto. Para voltar ao caminho antigo: cp /root/zaply-backend.env.antes-da-ia $API/.env && $PHP artisan config:cache && systemctl reload php8.4-fpm && systemctl restart 'zaply-queue*'"
}

case "${1:-}" in
    chave) chave ;;
    instalar) instalar ;;
    *) echo "Uso: bash $0 chave | instalar"; exit 1 ;;
esac
