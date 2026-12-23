import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx2")

from fastapi.testclient import TestClient  # noqa: E402

from src.llm_client import first_sentence  # noqa: E402
from src.rag import load_chunks  # noqa: E402
from src.schemas import CustomerFeatures  # noqa: E402

VALID = CustomerFeatures.model_config["json_schema_extra"]["example"]


@pytest.fixture()
def client(model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    for name in ("ANTHROPIC_API_KEY", "LLM_MODEL", "LLM_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    from src.api import app

    with TestClient(app) as c:
        yield c


def test_explain_returns_prediction_factors_and_text(client):
    r = client.post("/explain", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["threshold"] == pytest.approx(0.4)
    assert body["backend"] == "template" and body["fallback_reason"] is None
    assert body["explanation"]
    assert all(f["effect"] == "aumenta" for f in body["factors_up"])
    assert all(f["effect"] == "reduce" for f in body["factors_down"])
    # La plantilla usa un solo fragmento: cita ese y su frase aparece en el texto
    assert len(body["context_sources"]) == 1
    source, title = body["context_sources"][0].split("#", 1)
    chunk = next(c for c in load_chunks() if (c.source, c.title) == (source, title))
    assert first_sentence(chunk.text) in body["explanation"]


def test_explain_groups_redundant_variables_and_lists_their_components(client):
    body = client.post("/explain", json=VALID).json()
    factors = {f["feature"]: f for f in body["factors_up"] + body["factors_down"]}
    groups = [f for f in factors.values() if f["components"]]
    assert groups
    for group in groups:
        total = sum(c["contribution"] for c in group["components"])
        assert group["contribution"] == pytest.approx(total, abs=1e-4)


def test_backend_that_receives_three_fragments_cites_three(client):
    class ThreeFragments:
        name = "anthropic"
        max_context = 3

        def explain(self, case):
            return f"recibí {len(case.context)}"

    client.app.state.explainer = ThreeFragments()
    body = client.post("/explain", json=VALID).json()
    assert body["explanation"] == "recibí 3" and len(body["context_sources"]) == 3


def test_explain_probability_matches_predict(client):
    explained = client.post("/explain", json=VALID).json()
    predicted = client.post("/predict", json=VALID).json()
    assert explained["churn_probability"] == pytest.approx(predicted["churn_probability"], abs=1e-6)
    assert explained["churn_prediction"] == predicted["churn_prediction"]


def test_explain_invalid_input_returns_422(client):
    assert client.post("/explain", json={**VALID, "Contract": "Three year"}).status_code == 422


def test_failing_llm_backend_falls_back_to_template(client):
    class Broken:
        name = "anthropic"
        max_context = 3

        def explain(self, case):
            raise ConnectionError("sin red")

    client.app.state.explainer = Broken()
    body = client.post("/explain", json=VALID).json()
    assert body["backend"] == "template"
    assert body["fallback_reason"] == "anthropic falló: ConnectionError"
    assert len(body["context_sources"]) == 1  # solo lo que usó la plantilla
    assert body["explanation"]


def test_health_and_predict_still_work_without_knowledge_base(model_path, monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("KNOWLEDGE_DIR", str(tmp_path / "no_existe"))
    from src.api import app

    with TestClient(app) as c:
        assert c.get("/health").status_code == 200
        assert c.post("/predict", json=VALID).status_code == 200
        body = c.post("/explain", json=VALID).json()
        assert body["context_sources"] == []


def test_cited_fact_belongs_to_the_customer_segment(client):
    """Un cliente DSL con contrato de dos años no debe leer el dato de «mes a mes con fibra»."""
    customer = {**VALID, "InternetService": "DSL", "Contract": "Two year", "tenure": 60, "PaymentMethod": "Mailed check"}
    chunks = {f"{c.source}#{c.title}": c for c in load_chunks()}
    sources = client.post("/explain", json=customer).json()["context_sources"]
    assert sources  # sin fuentes, el bucle de abajo no comprobaría nada
    for source in sources:
        assert chunks[source].applies_to(customer)
