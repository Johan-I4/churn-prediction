import pytest

from src.rag import Retriever, load_chunks
from src.rag.retriever import split_markdown


def test_split_markdown_one_chunk_per_heading():
    text = "# Título\nintro que se descarta\n\n## A\nuno\n\n## B\ndos\ntres\n"
    chunks = split_markdown(text, "x.md")
    assert [c.title for c in chunks] == ["A", "B"]
    assert chunks[1].text == "B\ndos\ntres"
    assert all(c.source == "x.md" for c in chunks)


def test_real_knowledge_base_loads():
    chunks = load_chunks()
    assert len(chunks) >= 8
    assert {c.source for c in chunks} >= {"umbral_y_modelo.md", "factores_de_riesgo.md", "limitaciones.md"}


@pytest.fixture(scope="module")
def retriever():
    return Retriever.from_directory()


@pytest.mark.parametrize(
    "query, expected_title",
    [
        ("umbral 0.34 maximiza el beneficio neto, cliente perdido vale 500", "Umbral de decisión por costos"),
        ("Contrato Contract Month-to-month Internet InternetService Fiber optic", "Contrato mes a mes (Month-to-month) con fibra óptica (Fiber optic)"),
        ("Método de pago PaymentMethod Electronic check", "Método de pago con cheque electrónico (Electronic check)"),
        ("causalidad asociación", "Asociación, no causalidad"),
    ],
)
def test_top_result_is_the_expected_chunk(retriever, query, expected_title):
    results = retriever.search(query, k=3)
    assert results, "no recuperó nada"
    assert results[0][0].title == expected_title


def test_scores_are_sorted_and_k_is_respected(retriever):
    results = retriever.search("churn contrato antigüedad", k=2)
    assert len(results) <= 2
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True)


def test_irrelevant_or_empty_query_returns_nothing(retriever):
    assert retriever.search("   ") == []
    assert retriever.search("zzzz qqqq wwww") == []


def test_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_chunks(tmp_path / "no_existe")


# --------------------------------------------------------------- fragmentos que solo aplican a un segmento
SEGMENTED = """## Mensual con fibra
<!-- aplica: Contract=Month-to-month; InternetService=Fiber optic -->
Dato del segmento.

## Contratos largos
<!-- aplica: Contract=One year|Two year -->
Dato de contratos.

## Primer año
<!-- aplica: tenure<=12 -->
Dato de antigüedad.

## General
Dato para todos.
"""


def test_condition_is_parsed_and_removed_from_the_text():
    chunk = split_markdown(SEGMENTED, "x.md")[0]
    assert chunk.text == "Mensual con fibra\nDato del segmento."
    assert chunk.conditions == ("Contract=Month-to-month", "InternetService=Fiber optic")


@pytest.mark.parametrize(
    "customer, expected",
    [
        ({"Contract": "Month-to-month", "InternetService": "Fiber optic", "tenure": 30}, {"Mensual con fibra", "General"}),
        ({"Contract": "Month-to-month", "InternetService": "DSL", "tenure": 12}, {"Primer año", "General"}),
        ({"Contract": "Two year", "InternetService": "Fiber optic", "tenure": 13}, {"Contratos largos", "General"}),
    ],
)
def test_search_skips_segments_the_customer_does_not_belong_to(customer, expected):
    retriever = Retriever(split_markdown(SEGMENTED, "x.md"))
    found = retriever.search("dato segmento contratos antigüedad todos", k=9, customer=customer)
    assert {chunk.title for chunk, _ in found} == expected


def test_malformed_condition_fails_when_loading():
    with pytest.raises(ValueError, match="aplica"):
        split_markdown("## A\n<!-- aplica: Contract -->\ntexto", "x.md")


def test_several_condition_lines_add_up():
    chunk = split_markdown("## A\n<!-- aplica: Contract=One year -->\n<!-- aplica: tenure<=12 -->\ntexto", "x.md")[0]
    assert chunk.conditions == ("Contract=One year", "tenure<=12")


def test_spaces_around_the_options_are_ignored():
    chunk = split_markdown("## A\n<!-- aplica: Contract = One year | Two year -->\ntexto", "x.md")[0]
    assert chunk.applies_to({"Contract": "One year"})
    assert chunk.applies_to({"Contract": "Two year"})
    assert not chunk.applies_to({"Contract": "Month-to-month"})


def test_every_segment_fact_in_the_knowledge_base_declares_who_it_applies_to():
    facts = [c for c in load_chunks() if c.source == "factores_de_riesgo.md"]
    assert facts and all(c.conditions for c in facts)
