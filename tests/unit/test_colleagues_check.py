"""Colegas do cadastro: o parse só aceita dados no formato e refs que vieram na entrada."""

from kontaty_ai.contracts.v1.registrations import ColleaguesRequest
from kontaty_ai.features import colleagues_check
from kontaty_ai.llm.gemini import GenerationResult

COMMON = {"workspace_id": 1, "agent_id": 1, "mode": "on"}


def _req() -> ColleaguesRequest:
    return ColleaguesRequest(
        **COMMON,
        linhas=["Zé Silva, zap 21 9 8765 4321", "Bia bia@hotel.com", "sem nada"],
        pessoas=[{"ref": "u1", "nome": "José da Silva"}, {"ref": "u2", "nome": "Beatriz Costa"}],
    )


def test_build_sem_dado_pessoal_no_trace() -> None:
    prepared = colleagues_check.build(_req())
    assert prepared.trace_input == {"linhas": 3, "pessoas": 2}
    assert "José da Silva" in prepared.known_names
    assert "Zé Silva" in prepared.call.contents[0]["parts"][0]["text"]


def test_parse_filtra_formato_e_refs() -> None:
    data = {
        "colegas": [
            {"linha": 0, "nome": "Zé Silva", "cpf": "123", "whatsapp": "(21) 98765-4321", "email": "", "parecidos": ["u1", "x9"]},
            {"linha": 1, "nome": "Bia", "cpf": "", "whatsapp": "", "email": "BIA@hotel.com", "parecidos": ["u2", "u2"]},
            {"linha": 7, "nome": "fora", "cpf": "", "whatsapp": "", "email": "", "parecidos": []},
        ]
    }
    out = colleagues_check.parse(_req(), GenerationResult(text="", model="m", data=data))["colegas"]
    assert len(out) == 3
    assert out[0] == {"linha": 0, "nome": "Zé Silva", "cpf": None, "whatsapp": "21987654321", "email": None, "parecidos": ["u1"]}
    assert out[1]["email"] == "bia@hotel.com" and out[1]["parecidos"] == ["u2"]
    assert out[2] == {"linha": 2, "nome": None, "cpf": None, "whatsapp": None, "email": None, "parecidos": []}
