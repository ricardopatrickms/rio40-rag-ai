"""Extrai campos estruturados de um pedido de reserva."""

import re
import unicodedata
from typing import Any

from kontaty_ai.contracts.v1.reservations import ExtractRequest
from kontaty_ai.features.base import Prepared, text_message
from kontaty_ai.llm.gemini import GenerationResult, ModelCall
from kontaty_ai.llm.prompts import reservation_extract as prompt

FEATURE = "reservation_extract"
PROMPT_VERSION = prompt.VERSION

CAMPOS_INCERTOS = {
    "data",
    "passeio",
    "ponto",
    "hotel",
    "quarto",
    "horario",
    "nome",
    "documento",
    "nascimento",
    "idioma",
    "email",
    "pais",
    "whatsapp",
    "passageiros",
}
FAIXAS = {"adulto", "jovem", "crianca", "idoso", "infantil"}
IDIOMAS = {"pt", "en", "es", "fr", "it", "de"}
EMBARQUES = {"hotel", "ponto"}


def _blank(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def build(req: ExtractRequest) -> Prepared:
    system = prompt.system(
        req.hoje,
        req.passeios,
        req.pontos,
        req.voz,
        bool(req.arquivos),
        req.lingua,
    )
    parts: list[dict[str, Any]] = []
    for arquivo in req.arquivos:
        parts.append({"inlineData": {"mimeType": arquivo.mime_type, "data": arquivo.file_base64}})
    texto = req.texto.strip()
    parts.append({"text": f"DOCUMENTO:\n{texto}" if texto else "Leia o documento anexo."})

    call = ModelCall(
        system=system,
        contents=[{"role": "user", "parts": parts}] if parts else [text_message("Leia o documento.")],
        temperature=0.1,
        max_output_tokens=4096,
        response_schema=prompt.SCHEMA,
    )
    return Prepared(
        call=call,
        trace_input={
            "voz": req.voz,
            "lingua": req.lingua,
            "arquivos": len(req.arquivos),
            "texto_chars": len(texto),
            "passeios": len(req.passeios),
            "pontos": len(req.pontos),
        },
    )


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFKD", text or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower().strip()
    return re.sub(r"[^a-z0-9\s]+", " ", s)


def _palavras(text: str) -> set[str]:
    return {w for w in _norm(text).split() if len(w) > 2}


def _token_score(tok: str, palavras_nome: set[str]) -> int:
    if tok in palavras_nome:
        return 2
    for w in palavras_nome:
        if (w.startswith(tok) or tok.startswith(w)) and abs(len(w) - len(tok)) <= 2:
            return 1
    return 0


# Palavras do documento/nome que não ajudam a distinguir o produto.
_STOP_PASSEIO = {
    "passeio",
    "passeios",
    "tour",
    "tours",
    "pacote",
    "pacotes",
    "reserva",
    "produto",
    "completo",
    "com",
    "sem",
    "para",
    "dia",
    "noite",
    "manha",
    "tarde",
    "saindo",
    "cais",
    "dos",
    "das",
    "mais",
}


def _passeio_candidatos(texto: str | None, catalogo: list[str]) -> tuple[str | None, list[str]]:
    """Retorna (certo|None, opcoes). Prioriza destino (angra) sobre prefixo frouxo (premio≈premium)."""
    alvo = _norm(texto or "")
    if not alvo or not catalogo:
        return None, []
    itens = [(nome, _norm(nome)) for nome in catalogo if _norm(nome)]
    iguais = [n for n, nn in itens if nn == alvo]
    if len(iguais) == 1:
        return iguais[0], []
    if len(iguais) > 1:
        return None, iguais[:4]
    # Texto curto contido no nome (ex.: "angra dos reis"); frases longas pulam este passo.
    if len(alvo) <= 40:
        contem = [n for n, nn in itens if alvo in nn]
        if len(contem) == 1:
            return contem[0], []
        if len(contem) > 1:
            return None, contem[:4]
    tokens = [w for w in _palavras(alvo) if len(w) >= 3 and w not in _STOP_PASSEIO]
    if tokens:
        ranque: list[tuple[str, int]] = []
        for nome, nn in itens:
            px = _palavras(nn)
            score = sum(_token_score(tok, px) for tok in tokens)
            if score > 0:
                ranque.append((nome, score))
        ranque.sort(key=lambda r: (-r[1], len(r[0])))
        if ranque:
            top = ranque[0][1]
            hit = [n for n, s in ranque if s == top]
            if len(hit) == 1:
                return hit[0], []
            if len(hit) <= 6:
                return None, hit[:4]
    return None, []


def parse(req: ExtractRequest, result: GenerationResult) -> dict[str, Any]:
    raw = result.data or {}
    passageiros = None
    if raw.get("tem_passageiros") and isinstance(raw.get("passageiros"), dict):
        p = raw["passageiros"]
        passageiros = {
            "adulto": max(0, int(p.get("adulto") or 0)),
            "jovem": max(0, int(p.get("jovem") or 0)),
            "crianca": max(0, int(p.get("crianca") or 0)),
            "idoso": max(0, int(p.get("idoso") or 0)),
            "infantil": max(0, int(p.get("infantil") or 0)),
        }

    acompanhantes: list[dict[str, Any]] = []
    if isinstance(raw.get("acompanhantes"), list):
        for item in raw["acompanhantes"][:20]:
            if not isinstance(item, dict):
                continue
            faixa = _blank(item.get("faixa"))
            acompanhantes.append(
                {
                    "nome": _blank(item.get("nome")),
                    "sobrenome": _blank(item.get("sobrenome")),
                    "documento": _blank(item.get("documento")),
                    "nascimento": _blank(item.get("nascimento")),
                    "faixa": faixa if faixa in FAIXAS else None,
                }
            )

    idioma = _blank(raw.get("idioma"))
    embarque = _blank(raw.get("embarque"))
    catalogo = list(req.passeios or [])
    texto_doc = (req.texto or "").strip()

    passeio = _blank(raw.get("passeio"))
    if passeio and catalogo:
        if passeio not in catalogo:
            certo, _ = _passeio_candidatos(passeio, catalogo)
            passeio = certo  # None se inventado

    # Destino no texto do documento manda: "angra premio" → candidatos Angra (não Premium de outro lugar).
    certo_txt, cand_txt = _passeio_candidatos(texto_doc, catalogo) if texto_doc and catalogo else (None, [])
    if certo_txt:
        passeio = certo_txt
    elif cand_txt:
        # Vários do mesmo destino: não fixa um chute da IA; pede confirmação.
        passeio = None

    incertos: list[dict[str, Any]] = []
    if isinstance(raw.get("incertos"), list):
        for item in raw["incertos"][:12]:
            if not isinstance(item, dict):
                continue
            campo = str(item.get("campo") or "")
            if campo not in CAMPOS_INCERTOS:
                continue
            # Já resolvemos o passeio pelo texto → descarta dúvida residual da IA.
            if campo == "passeio" and passeio:
                continue
            opcoes = item.get("opcoes") if isinstance(item.get("opcoes"), list) else []
            lido = (_blank(item.get("lido")) or "")[:200] or None
            opcoes_limpas = [str(o)[:120] for o in opcoes[:4]]
            if campo == "passeio" and catalogo:
                base = lido or texto_doc or passeio
                certo, cand = _passeio_candidatos(base, catalogo)
                if certo:
                    opcoes_limpas = [certo]
                elif cand:
                    opcoes_limpas = cand
            incertos.append(
                {
                    "campo": campo,
                    "lido": lido,
                    "motivo": (_blank(item.get("motivo")) or "")[:200] or None,
                    "opcoes": opcoes_limpas,
                }
            )

    if catalogo and not passeio:
        lido_passeio = next(
            (i.get("lido") for i in incertos if i.get("campo") == "passeio" and i.get("lido")),
            None,
        ) or (texto_doc[:200] if texto_doc else None)
        certo, cand = certo_txt, cand_txt
        if not certo and not cand:
            certo, cand = _passeio_candidatos(lido_passeio, catalogo)
        if certo:
            passeio = certo
            incertos = [i for i in incertos if i.get("campo") != "passeio"]
        elif cand:
            incertos = [i for i in incertos if i.get("campo") != "passeio"]
            incertos.append(
                {
                    "campo": "passeio",
                    "lido": lido_passeio,
                    "motivo": "Múltiplos passeios da lista podem corresponder a este trecho.",
                    "opcoes": cand,
                }
            )

    duvidas = []
    if isinstance(raw.get("duvidas"), list):
        duvidas = [str(d).strip() for d in raw["duvidas"] if str(d).strip()][:6]

    idioma_ok = idioma if idioma in IDIOMAS else None
    # Remove "idioma não informado" sem trecho lido — vira dúvida falsa e bloqueia o campo no form.
    incertos_limpos: list[dict[str, Any]] = []
    for item in incertos:
        if item.get("campo") == "idioma":
            lido_i = item.get("lido")
            motivo_i = (item.get("motivo") or "").lower()
            sem_evidencia = not lido_i and any(
                x in motivo_i
                for x in ("não informado", "nao informado", "não consta", "nao consta", "assumido")
            )
            if sem_evidencia:
                continue
            if idioma_ok and not lido_i:
                continue
        incertos_limpos.append(item)

    dados = {
        "data": _blank(raw.get("data")),
        "passeio": passeio,
        "embarque": embarque if embarque in EMBARQUES else None,
        "ponto": _blank(raw.get("ponto")),
        "hotel": _blank(raw.get("hotel")),
        "quarto": _blank(raw.get("quarto")),
        "horario": _blank(raw.get("horario")),
        "nome": _blank(raw.get("nome")),
        "sobrenome": _blank(raw.get("sobrenome")),
        "documento": _blank(raw.get("documento")),
        "nascimento": _blank(raw.get("nascimento")),
        "idioma": idioma_ok,
        "email": _blank(raw.get("email")),
        "pais": _blank(raw.get("pais")),
        "whatsapp": _blank(raw.get("whatsapp")),
        "passageiros": passageiros,
        "acompanhantes": acompanhantes,
        "observacoes": _blank(raw.get("observacoes")),
        "duvidas": duvidas,
        "incertos": incertos_limpos,
    }
    return {"dados": dados}
