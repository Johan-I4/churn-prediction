import pytest
from pydantic import ValidationError

from src.data import DEFAULT_DATA_PATH, load_xy
from src.schemas import INTERNET_ADDONS, CustomerFeatures

VALID = CustomerFeatures.model_config["json_schema_extra"]["example"]


def test_valid_customer():
    assert CustomerFeatures(**VALID).tenure == 5


@pytest.mark.parametrize(
    "field,value",
    [
        ("Contract", "Three year"),
        ("tenure", -1),
        ("MonthlyCharges", -10.0),
        ("SeniorCitizen", 2),
        ("gender", "Otro"),
    ],
)
def test_invalid_values_are_rejected(field, value):
    with pytest.raises(ValidationError):
        CustomerFeatures(**{**VALID, field: value})


def test_missing_and_extra_fields_are_rejected():
    missing = {k: v for k, v in VALID.items() if k != "tenure"}
    with pytest.raises(ValidationError):
        CustomerFeatures(**missing)
    with pytest.raises(ValidationError):
        CustomerFeatures(**VALID, customerID="X")


# --------------------------------------------------------------- coherencia entre campos
NO_INTERNET = {"InternetService": "No", **dict.fromkeys(INTERNET_ADDONS, "No internet service")}
NO_PHONE = {"PhoneService": "No", "MultipleLines": "No phone service"}


@pytest.mark.parametrize("changes", [NO_INTERNET, NO_PHONE])
def test_customers_without_one_service_are_valid(changes):
    CustomerFeatures(**{**VALID, **changes})


@pytest.mark.parametrize("addon", INTERNET_ADDONS)
def test_addon_without_internet_is_rejected(addon):
    with pytest.raises(ValidationError, match=addon):
        CustomerFeatures(**{**VALID, **NO_INTERNET, addon: "Yes"})


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"OnlineSecurity": "No internet service"}, "OnlineSecurity"),  # sí tiene fibra
        ({"PhoneService": "No", "MultipleLines": "Yes"}, "MultipleLines"),
        ({"PhoneService": "Yes", "MultipleLines": "No phone service"}, "MultipleLines"),
        ({**NO_INTERNET, **NO_PHONE}, "ni teléfono ni internet"),
    ],
)
def test_impossible_combinations_are_rejected(changes, message):
    with pytest.raises(ValidationError, match=message):
        CustomerFeatures(**{**VALID, **changes})


@pytest.mark.skipif(not DEFAULT_DATA_PATH.exists(), reason="falta el CSV real")
def test_every_real_customer_is_accepted():
    """Las reglas describen los datos: no deben rechazar a ningún cliente que sí existe."""
    X, _ = load_xy()
    for record in X.to_dict(orient="records"):
        CustomerFeatures(**record)
