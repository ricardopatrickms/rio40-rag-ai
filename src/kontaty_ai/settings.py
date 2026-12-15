"""Configuração do serviço, toda por variável de ambiente (.env fora do git)."""

from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def parse_keys(raw: str) -> dict[str, str]:
    """ "k1:segredo1,k2:segredo2" -> {"k1": "segredo1", "k2": "segredo2"}. Igual ao Laravel."""
    keys: dict[str, str] = {}
    for pair in raw.split(","):
        key_id, _, secret = pair.strip().partition(":")
        if key_id and secret:
            keys[key_id] = secret
    return keys


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    environment: str = "local"

    # Laravel -> Python: chaves aceitas ("id:segredo", vírgula). Mais de uma
    # só durante a troca de chave.
    ai_service_keys: SecretStr = SecretStr("")
    signature_window: int = 300

    # Token de escopo do turno (o Laravel emite, aqui só se confere).
    ai_scope_secret: SecretStr = SecretStr("")

    # Python -> Laravel (/internal/ai): outra chave, a do sentido contrário.
    laravel_url: str = "http://host.docker.internal:8083"
    laravel_key_id: str = "p1"
    laravel_secret: SecretStr = SecretStr("")
    laravel_timeout: float = 10.0

    # Postgres: estado de execução do LangGraph e tabelas próprias.
    database_url: str = "postgresql://kontaty_ai:kontaty_ai@postgres:5432/kontaty_ai"
    db_pool_max: int = 10
    # Chave do EncryptedSerializer do LangGraph: exatamente 16, 24 ou 32
    # bytes (V14). Lida pelo próprio LangGraph em LANGGRAPH_AES_KEY.
    langgraph_aes_key: SecretStr = SecretStr("")

    qdrant_url: str = "http://qdrant:6333"
    qdrant_api_key: SecretStr = SecretStr("")
    # Segundos por chamada ao Qdrant; passou disso vira vector_store_unavailable.
    qdrant_timeout: int = Field(default=10, ge=1)

    # RAG (etapa 4). Trocar o modelo de embedding exige outra coleção:
    # vetores de modelos diferentes não se comparam.
    qdrant_collection: str = "knowledge_ge2_768"
    embedding_model: str = "gemini-embedding-2"
    embedding_dimensions: int = Field(default=768, ge=1)
    # Pedaços curtos: a busca traz só o trecho que responde, não o material
    # inteiro (06/12/2026; era 1200/150). Mudou, rodar `ai:reindex --all`.
    rag_chunk_size: int = Field(default=500, ge=100)
    rag_chunk_overlap: int = Field(default=60, ge=0)

    # Langfuse Cloud. Sem chaves o SDK fica desligado, sem erro (V13).
    langfuse_public_key: str = ""
    langfuse_secret_key: SecretStr = SecretStr("")
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_timeout: int = 5
    # Chave do pseudônimo de contato, lead e conversa nos traces (seção 14.6).
    pseudonym_key: SecretStr = SecretStr("")

    # Gemini (etapa 3). Mesmo modelo e mesma URL do caminho antigo no Laravel,
    # para a comparação na sombra medir o serviço e não uma troca de modelo.
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-3.5-flash-lite"
    # Se o modelo principal falhar com 503/429, tenta este (vazio = sem fallback).
    gemini_fallback_model: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_timeout: float = 60.0

    # Limpeza (seção 9.5). Começa só contando; remoção de verdade só depois
    # da primeira semana conferida.
    retention_apply: bool = False
    retention_batch: int = 5000
    retention_threads_per_run: int = Field(default=2000, ge=1)

    @field_validator("langgraph_aes_key")
    @classmethod
    def _aes_len(cls, v: SecretStr) -> SecretStr:
        raw = v.get_secret_value()
        if raw and len(raw.encode()) not in (16, 24, 32):
            raise ValueError("LANGGRAPH_AES_KEY precisa ter 16, 24 ou 32 bytes")
        return v

    @property
    def incoming_keys(self) -> dict[str, str]:
        return parse_keys(self.ai_service_keys.get_secret_value())

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key.get_secret_value())


@lru_cache
def get_settings() -> Settings:
    return Settings()
