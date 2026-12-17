"""Colegas do cadastro: separa nome, CPF, WhatsApp e e-mail de cada linha e aponta nomes parecidos já cadastrados."""

import json
import re
from typing import Any

from kontaty_ai.contracts.v1.registrations import ColleaguesRequest
from kontaty_ai.features.base import Prepared, text_message
from kontaty_ai.llm.gemini import GenerationResult, ModelCall
from kontaty_ai.llm.prompts import colleagues_check as prompt

FEATURE = "colleagues_check"
PROMPT_VERSION = prompt.VERSION

_EMAIL = re.compile(r"^[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}$", re.IGNORECASE)


def build(req: ColleaguesRequest) -> Prepared:
    entrada = {
        "LINHAS": [{"linha": i, "texto": t} for i, t in enumerate(req.linhas)],
        "PESSOAS": [{"ref": p.ref, "nome": p.nome} for p in req.pessoas],
    }
    call = ModelCall(
        system=prompt.system(),
        contents=[text_message(json.dumps(entrada, ensure_ascii=False))],
        temperature=0.0,
        max_output_tokens=4096,
        response_schema=prompt.SCHEMA,
    )
    nomes = tuple(p.nome for p in req.pessoas)
    # Trace sem dado pessoal: só tamanhos.
    return Prepared(call=call, trace_input={"linhas": len(req.linhas), "pessoas": len(req.pessoas)}, known_names=nomes)


def _texto(value: Any) -> str | None:
    s = str(value or "").strip()
    return s or None


def _digitos(value: Any) -> str:
    return re.sub(r"\D+", "", str(value or ""))


def parse(req: ColleaguesRequest, result: GenerationResult) -> dict[str, Any]:
    raw = result.data or {}
    refs = {p.ref for p in req.pessoas}
    por_linha: dict[int, dict[str, Any]] = {}
    for item in raw.get("colegas") or []:
        if not isinstance(item, dict):
            continue
        try:
            i = int(item.get("linha"))
        except (TypeError, ValueError):
            continue
        if i < 0 or i >= len(req.linhas) or i in por_linha:
            continue
        cpf = _digitos(item.get("cpf"))
        fone = _digitos(item.get("whatsapp"))
        email = (_texto(item.get("email")) or "").lower()
        parecidos = item.get("parecidos") if isinstance(item.get("parecidos"), list) else []
        por_linha[i] = {
            "linha": i,
            "nome": (_texto(item.get("nome")) or "")[:200] or None,
            # O painel confere o dígito do CPF; aqui só descarta o que nem tem o tamanho.
            "cpf": cpf if len(cpf) == 11 else None,
            "whatsapp": fone if 8 <= len(fone) <= 15 else None,
            "email": email if _EMAIL.match(email) else None,
            # Só refs que vieram na entrada (a IA não inventa pessoa).
            "parecidos": list(dict.fromkeys(str(r) for r in parecidos if str(r) in refs))[:10],
        }
    colegas = [
        por_linha.get(i, {"linha": i, "nome": None, "cpf": None, "whatsapp": None, "email": None, "parecidos": []})
        for i in range(len(req.linhas))
    ]
    return {"colegas": colegas}
