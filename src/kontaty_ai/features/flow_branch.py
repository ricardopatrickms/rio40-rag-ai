"""Classificação da resposta do lead a um bloco-pergunta (FlowBranchResolver::classifyWithAi).

O casamento exato do botão continua no Laravel, sem IA.
"""

from typing import Any

from kontaty_ai.contracts.v1.flows import BranchOption, FlowBranchRequest
from kontaty_ai.features.base import Prepared, text_message
from kontaty_ai.llm.gemini import GenerationResult, ModelCall, php_int
from kontaty_ai.llm.prompts import flow_branch as prompt

FEATURE = "flow_branch"
PROMPT_VERSION = prompt.VERSION


def option_list(options: list[BranchOption]) -> str:
    lines = []
    for n, option in enumerate(options, start=1):
        label = option.label.strip()
        desc = (option.description or "").strip()
        # Botão não tem descrição própria: o título é a condição.
        if desc in ("", label):
            desc = f'o lead escolheu/quis dizer "{label}"' if label != "" else ""
        lines.append(f"{n}. " + (f"[{label}] " if label != "" else "") + desc)
    return "\n".join(lines)


def system_prompt(options: list[BranchOption]) -> str:
    return prompt.SYSTEM_PREFIX + option_list(options)


def user_text(req: FlowBranchRequest) -> str:
    question = (req.question or "").strip()
    head = f'Mensagem que enviamos: "{question[: prompt.QUESTION_MAX]}"\n\n' if question != "" else ""
    return head + f'Resposta do lead: "{req.reply}"'


def build(req: FlowBranchRequest) -> Prepared:
    text = user_text(req)
    call = ModelCall(
        system=system_prompt(req.options),
        contents=[text_message(text)],
        temperature=0.4,
        response_schema=prompt.SCHEMA,
    )
    return Prepared(call=call, trace_input={"text": text, "options": len(req.options)})


def parse(req: FlowBranchRequest, result: GenerationResult) -> dict[str, Any]:
    data = result.data or {}
    # Igual ao antigo: só `false` explícito é "não responde".
    responds = data.get("responde_a_pergunta", True) is not False
    option = php_int(data.get("opcao", 0))
    if option < 1 or option > len(req.options):
        option = 0
    return {"responds": responds, "option": option}
