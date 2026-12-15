"""Divisão de um material em pedaços e o texto que vai para o embedding.

Regras do contrato da etapa 4:
- texto do material = `content`; com arquivo e descrição, acrescenta
  `\\n\\nO que há no arquivo: {description}`;
- material de até 1.200 caracteres: um pedaço só, inteiro;
- maior que isso: `RecursiveCharacterTextSplitter` com `rag_chunk_size`
  (500) e sobreposição `rag_chunk_overlap` (60), separadores `\\n\\n`,
  `\\n`, `. `, ` `;
- no máximo 200 pedaços por material;
- material comum: o embedding é `title: {title} | text: {pedaço}`;
- Treinamento: um pedaço só, com o material inteiro, e o embedding é a fala do
  cliente (o trecho entre « e »). Sem «», o material inteiro.
"""

import re
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from kontaty_ai.rag.embeddings import document_text

MAX_CHUNKS = 200
# Até este tamanho o material não é dividido.
WHOLE_MAX_CHARS = 1200
TRAINING_CATEGORY = "Treinamento"
ATTACHMENT_LINE = "\n\nO que há no arquivo: "

# O "" final só entra em texto sem nenhum espaço maior que o pedaço (base64
# colado, por exemplo): sem ele sairia um pedaço gigante que o Gemini recusa.
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

_QUOTE = re.compile(r"«(.*?)»", re.DOTALL)


class TooManyChunks(ValueError):
    def __init__(self, count: int) -> None:
        super().__init__(f"{count} pedaços (máximo {MAX_CHUNKS})")
        self.count = count


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    # O pedaço sem prefixo: é o que vai no payload e volta na busca.
    text: str
    # O que vai para o embedding (com o prefixo de documento).
    embed_text: str


def material_text(content: str, attachment_description: str | None) -> str:
    description = (attachment_description or "").strip()
    if not description:
        return content
    return f"{content}{ATTACHMENT_LINE}{description}"


def training_quote(text: str) -> str | None:
    """A fala do cliente num material de Treinamento: o primeiro trecho entre « e »."""
    match = _QUOTE.search(text)
    if match is None:
        return None
    quote = match.group(1).strip()
    return quote or None


def splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    # keep_separator="end": o ". " fica no fim da frase, não no começo do
    # pedaço seguinte.
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
        keep_separator="end",
        strip_whitespace=True,
    )


def build_chunks(
    *,
    title: str,
    category: str | None,
    content: str,
    attachment_description: str | None,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Pedaços do material, na ordem. Material vazio devolve lista vazia."""
    text = material_text(content, attachment_description)
    if not text.strip():
        return []

    if category == TRAINING_CATEGORY:
        whole = text.strip()
        return [Chunk(0, whole, document_text(title, training_quote(whole) or whole))]

    # Material curto vai inteiro: cortado, a busca pode trazer só a metade que
    # não responde (o fim de uma orientação sem o começo).
    if len(text.strip()) <= WHOLE_MAX_CHARS:
        whole = text.strip()
        return [Chunk(0, whole, document_text(title, whole))]

    pieces = [p for p in splitter(chunk_size, chunk_overlap).split_text(text) if p.strip()]
    if len(pieces) > MAX_CHUNKS:
        raise TooManyChunks(len(pieces))
    return [Chunk(i, piece, document_text(title, piece)) for i, piece in enumerate(pieces)]
