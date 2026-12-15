"""Validadores de campo (contrato da etapa 5, seção 5). Código puro.

Cada validador devolve `(ok, valor_normalizado, motivo_do_erro)`. O motivo é
curto e em português, porque entra no `{erro}` dos modelos de pedido de novo.
Só o validador põe um campo em `valid`: o modelo só sugere o valor.

`exact(...)` é a versão estrita usada pelo atalho sem IA (seção 11.2): a
mensagem inteira tem de ser só o valor, sem outra frase.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

import dateparser
import phonenumbers
from email_validator import EmailNotValidError, validate_email

from kontaty_ai.engine.text import norm

Result = tuple[bool, str | None, str | None]


@dataclass(frozen=True)
class ValidationContext:
    """O que o validador precisa além do texto: agora, opções e horários do turno."""

    now: datetime | None = None
    options: list[str] = field(default_factory=list)
    # Horários válidos: os do turno (context.slots) e os oferecidos no anterior.
    slots: list[dict[str, str]] = field(default_factory=list)
    min: float | None = None
    max: float | None = None
    max_length: int | None = None


def _ok(value: str) -> Result:
    return True, value, None


def _fail(reason: str) -> Result:
    return False, None, reason


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


# Texto e nome ----------------------------------------------------------------


def validate_text(raw: str, ctx: ValidationContext) -> Result:
    value = raw.strip()
    if not value:
        return _fail("veio vazio")
    if ctx.max_length and len(value) > ctx.max_length:
        return _fail(f"passou de {ctx.max_length} caracteres")
    return _ok(value)


_NAME_CHARS = re.compile(r"^[^\W\d_]+(?:[\s'.-]+[^\W\d_]+)*\.?$", re.UNICODE)


def validate_name(raw: str, ctx: ValidationContext) -> Result:
    value = re.sub(r"\s+", " ", raw.strip())
    if re.search(r"\d", value):
        return _fail("nome não leva números")
    if len(re.findall(r"[^\W\d_]", value)) < 2:
        return _fail("nome muito curto")
    if len(value) > 80 or not _NAME_CHARS.match(value):
        return _fail("não parece um nome")
    return _ok(value)


# Contato ---------------------------------------------------------------------


def validate_email_value(raw: str, ctx: ValidationContext) -> Result:
    value = raw.strip().strip(".,;").strip("<>")
    if "@" not in value:
        return _fail("faltou o @")
    try:
        info = validate_email(value, check_deliverability=False)
    except EmailNotValidError:
        return _fail("formato inválido")
    if "." not in info.domain:
        return _fail("faltou o domínio")
    return _ok(info.normalized.lower())


def validate_phone(raw: str, ctx: ValidationContext) -> Result:
    value = raw.strip()
    if re.search(r"[a-zA-Z]", value):
        return _fail("telefone só com números")
    digits = _digits(value)
    if value.startswith("+"):
        try:
            parsed = phonenumbers.parse(value, None)
        except phonenumbers.NumberParseException:
            return _fail("número internacional inválido")
        if not phonenumbers.is_valid_number(parsed):
            return _fail("número internacional inválido")
        return _ok(phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164))
    if digits.startswith("55") and len(digits) in (12, 13):
        digits = digits[2:]
    if digits.startswith("0") and len(digits) in (11, 12):
        digits = digits[1:]
    if len(digits) not in (10, 11):
        return _fail("faltou o DDD" if len(digits) in (8, 9) else "quantidade de dígitos errada")
    try:
        parsed = phonenumbers.parse(digits, "BR")
    except phonenumbers.NumberParseException:
        return _fail("telefone inválido")
    if not phonenumbers.is_valid_number(parsed):
        return _fail("DDD ou número inválido")
    return _ok(phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164))


# Documentos ------------------------------------------------------------------


def cpf_ok(digits: str) -> bool:
    if len(digits) != 11 or digits == digits[0] * 11:
        return False
    for size in (9, 10):
        total = sum(int(digits[i]) * (size + 1 - i) for i in range(size))
        check = (total * 10) % 11 % 10
        if check != int(digits[size]):
            return False
    return True


def cnpj_ok(digits: str) -> bool:
    if len(digits) != 14 or digits == digits[0] * 14:
        return False
    weights = [5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]
    for size in (12, 13):
        w = weights if size == 12 else [6, *weights]
        total = sum(int(digits[i]) * w[i] for i in range(size))
        rest = total % 11
        check = 0 if rest < 2 else 11 - rest
        if check != int(digits[size]):
            return False
    return True


def validate_cpf(raw: str, ctx: ValidationContext) -> Result:
    if re.search(r"[a-zA-Z]", raw):
        return _fail("CPF só com números")
    digits = _digits(raw)
    if len(digits) != 11:
        return _fail("o CPF tem 11 números")
    if not cpf_ok(digits):
        return _fail("os dígitos verificadores não batem")
    return _ok(f"{digits[:3]}.{digits[3:6]}.{digits[6:9]}-{digits[9:]}")


def validate_cnpj(raw: str, ctx: ValidationContext) -> Result:
    if re.search(r"[a-zA-Z]", raw):
        return _fail("CNPJ só com números")
    digits = _digits(raw)
    if len(digits) != 14:
        return _fail("o CNPJ tem 14 números")
    if not cnpj_ok(digits):
        return _fail("os dígitos verificadores não batem")
    return _ok(f"{digits[:2]}.{digits[2:5]}.{digits[5:8]}/{digits[8:12]}-{digits[12:]}")


def validate_cep(raw: str, ctx: ValidationContext) -> Result:
    if re.search(r"[a-zA-Z]", raw.replace("CEP", "").replace("cep", "")):
        return _fail("CEP só com números")
    digits = _digits(raw)
    if len(digits) != 8:
        return _fail("o CEP tem 8 números")
    return _ok(f"{digits[:5]}-{digits[5:]}")


# Data e número ---------------------------------------------------------------

_DAY_ONLY = re.compile(r"^(?:dia\s+)?(\d{1,2})$")


def _relative_base(ctx: ValidationContext) -> datetime:
    now = ctx.now or datetime.now()
    return now.replace(tzinfo=None)


def validate_date(raw: str, ctx: ValidationContext) -> Result:
    text = norm(raw)
    if not text:
        return _fail("veio vazio")
    base = _relative_base(ctx)
    found: date | None = None
    if text in ("depois de amanha", "depois d amanha"):
        found = (base + timedelta(days=2)).date()
    elif text in ("hoje",):
        found = base.date()
    else:
        day = _DAY_ONLY.match(text)
        if day:
            d = int(day.group(1))
            if not 1 <= d <= 31:
                return _fail("dia inválido")
            month, year = base.month, base.year
            if d < base.day:
                month, year = (1, year + 1) if month == 12 else (month + 1, year)
            try:
                found = date(year, month, d)
            except ValueError:
                return _fail("dia inválido")
        else:
            # dateparser entende "amanhã", "15/03", "terça" a partir do agora do turno.
            parsed = dateparser.parse(
                raw.strip(),
                languages=["pt"],
                settings={
                    "RELATIVE_BASE": base,
                    "PREFER_DATES_FROM": "future",
                    "DATE_ORDER": "DMY",
                    "STRICT_PARSING": False,
                },
            )
            if parsed is None:
                return _fail("não reconheci a data")
            found = parsed.date()
    return _ok(found.isoformat())


_NUMBER = re.compile(r"^[-+]?(?:r\$\s*)?[\d.,]+$", re.IGNORECASE)


def parse_number(raw: str) -> float | None:
    text = raw.strip().lower().replace(" ", "")
    text = text.removeprefix("r$")
    if not text or not re.fullmatch(r"[-+]?[\d.,]+", text):
        return None
    sign = -1 if text.startswith("-") else 1
    text = text.lstrip("+-")
    if "," in text:
        # Formato brasileiro: ponto de milhar, vírgula decimal.
        text = text.replace(".", "").replace(",", ".")
    elif text.count(".") > 1 or re.fullmatch(r"\d{1,3}(?:\.\d{3})+", text):
        text = text.replace(".", "")
    try:
        return sign * float(text)
    except ValueError:
        return None


def validate_number(raw: str, ctx: ValidationContext) -> Result:
    value = parse_number(raw)
    if value is None:
        return _fail("não é um número")
    if ctx.min is not None and value < ctx.min:
        return _fail(f"o mínimo é {_fmt_number(ctx.min)}")
    if ctx.max is not None and value > ctx.max:
        return _fail(f"o máximo é {_fmt_number(ctx.max)}")
    return _ok(_fmt_number(value))


def _fmt_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


# Sim/não, opção, link --------------------------------------------------------

_YES = {
    "sim",
    "s",
    "ss",
    "claro",
    "isso",
    "pode",
    "pode ser",
    "ok",
    "okay",
    "quero",
    "aceito",
    "afirmativo",
    "com certeza",
    "certo",
    "correto",
    "exato",
    "yes",
    "positivo",
    "sim sim",
    "isso mesmo",
    "tenho",
    "uhum",
}
_NO = {
    "nao",
    "n",
    "nn",
    "nope",
    "negativo",
    "nunca",
    "nao quero",
    "de jeito nenhum",
    "no",
    "nao obrigado",
    "nao obrigada",
    "nao tenho",
    "jamais",
    "nem",
}


def validate_boolean(raw: str, ctx: ValidationContext) -> Result:
    text = norm(raw)
    if text in _YES:
        return _ok("sim")
    if text in _NO:
        return _ok("não")
    return _fail("responda sim ou não")


def validate_option(raw: str, ctx: ValidationContext) -> Result:
    if not ctx.options:
        return _fail("sem opções configuradas")
    text = norm(raw)
    if not text:
        return _fail("veio vazio")
    normalized = [norm(o) for o in ctx.options]
    for option, n in zip(ctx.options, normalized, strict=True):
        if text == n:
            return _ok(option)
    if text.isdigit() and 1 <= int(text) <= len(ctx.options):
        return _ok(ctx.options[int(text) - 1])
    # Frase que cita exatamente uma opção ("quero o plano anual").
    contained = [
        option
        for option, n in zip(ctx.options, normalized, strict=True)
        if n and re.search(rf"(?:^|\s){re.escape(n)}(?:\s|$)", text)
    ]
    if len(contained) == 1:
        return _ok(contained[0])
    return _fail("não é uma das opções")


_URL = re.compile(r"^(https?://)?([a-z0-9-]+\.)+[a-z]{2,}(?::\d+)?(/\S*)?$", re.IGNORECASE)


def validate_url(raw: str, ctx: ValidationContext) -> Result:
    value = raw.strip().strip("<>")
    if " " in value or not _URL.match(value):
        return _fail("não parece um link")
    if not value.lower().startswith(("http://", "https://")):
        value = "https://" + value
    return _ok(value)


# Horário da agenda -----------------------------------------------------------


def _instant(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def validate_slot(raw: str, ctx: ValidationContext) -> Result:
    """Só um dos horários do turno ou do anterior. O modelo nunca inventa horário."""
    if not ctx.slots:
        return _fail("sem horários livres agora")
    text = raw.strip()
    wanted = _instant(text)
    for slot in ctx.slots:
        start = slot.get("start", "")
        if text == start:
            return _ok(start)
        got = _instant(start)
        if wanted is not None and got is not None and wanted.tzinfo and got.tzinfo and wanted == got:
            return _ok(start)
    n = norm(text)
    for slot in ctx.slots:
        if n and n == norm(slot.get("label", "")):
            return _ok(slot["start"])
    if n.isdigit() and 1 <= int(n) <= len(ctx.slots):
        return _ok(ctx.slots[int(n) - 1]["start"])
    # O modelo às vezes devolve o código com os colchetes do prompt ou dentro
    # de uma frase: vale se exatamente um dos horários livres aparece no texto.
    inside = [slot["start"] for slot in ctx.slots if slot.get("start") and slot["start"] in text]
    if len(inside) == 1:
        return _ok(inside[0])
    return _fail("esse horário não está entre os livres")


VALIDATORS: dict[str, Callable[[str, ValidationContext], Result]] = {
    "text": validate_text,
    "name": validate_name,
    "email": validate_email_value,
    "phone": validate_phone,
    "cpf": validate_cpf,
    "cnpj": validate_cnpj,
    "cep": validate_cep,
    "date": validate_date,
    "number": validate_number,
    "boolean": validate_boolean,
    "option": validate_option,
    "url": validate_url,
    "slot": validate_slot,
}


def validate(field_type: str, raw: Any, ctx: ValidationContext | None = None) -> Result:
    """Valida um valor para o tipo do campo. Tipo desconhecido vale como texto."""
    if raw is None:
        return _fail("veio vazio")
    fn = VALIDATORS.get(field_type, validate_text)
    return fn(str(raw), ctx or ValidationContext())


# Atalho sem IA ----------------------------------------------------------------

# Tipos em que "a mensagem inteira é o valor" é reconhecível sem ambiguidade.
# Nome e texto livre ficam de fora: "quanto custa" passaria como nome.
_EXACT_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"^\s*\S+@\S+\.\S+\s*$"),
    "phone": re.compile(r"^\s*\+?[\d\s().-]{8,20}\s*$"),
    "cpf": re.compile(r"^\s*\d{3}\.?\d{3}\.?\d{3}-?\d{2}\s*$"),
    "cnpj": re.compile(r"^\s*\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}\s*$"),
    "cep": re.compile(r"^\s*\d{5}-?\d{3}\s*$"),
    "date": re.compile(r"^\s*\d{1,2}/\d{1,2}(?:/\d{2,4})?\s*$"),
    "number": re.compile(r"^\s*[-+]?(?:R\$\s*)?[\d.,]+\s*$", re.IGNORECASE),
    "url": re.compile(r"^\s*(https?://)?([a-z0-9-]+\.)+[a-z]{2,}(/\S*)?\s*$", re.IGNORECASE),
}


def exact(field_type: str, raw: str, ctx: ValidationContext | None = None) -> Result | None:
    """Valor exato para o atalho, ou None quando a mensagem precisa do `understand`.

    Devolve o resultado do validador (que pode ser inválido: um CPF só com
    números mas dígito errado é "valor do tipo", inválido, sem IA).
    """
    ctx = ctx or ValidationContext()
    text = raw.strip()
    if not text or "\n" in text:
        return None
    if field_type in _EXACT_PATTERNS:
        if not _EXACT_PATTERNS[field_type].match(text):
            return None
        return validate(field_type, text, ctx)
    if field_type == "boolean":
        result = validate_boolean(text, ctx)
        return result if result[0] else None
    if field_type == "option":
        n = norm(text)
        if any(n == norm(o) for o in ctx.options) or (n.isdigit() and 1 <= int(n) <= len(ctx.options)):
            return validate_option(text, ctx)
        return None
    if field_type == "slot":
        n = norm(text)
        if any(n == norm(s.get("label", "")) or text == s.get("start") for s in ctx.slots):
            return validate_slot(text, ctx)
        return None
    return None
