import inspect
import json
from importlib.resources import files

import pytest

from kneemechbridge.registry import (
    REGISTRY_SCHEMA_VERSION,
    get_model,
    list_models,
    models_for_output,
    registry_as_dict,
)


def _resolve_code_location(location: str):
    module_name, attribute_path = location.rsplit(".", 1)
    if location.startswith("data/"):
        return None
    try:
        module = __import__(module_name, fromlist=[attribute_path])
        return getattr(module, attribute_path)
    except (ImportError, AttributeError):
        # Class methods and nested attributes need a progressively shorter module prefix.
        parts = location.split(".")
        for split in range(len(parts) - 1, 0, -1):
            try:
                value = __import__(".".join(parts[:split]), fromlist=[parts[split]])
            except ImportError:
                continue
            for part in parts[split:]:
                value = getattr(value, part)
            return value
        raise


def test_packaged_registry_is_valid_complete_and_unique():
    models = list_models()
    assert len(models) >= 20
    assert len({model.model_id for model in models}) == len(models)
    assert registry_as_dict()["schema_version"] == REGISTRY_SCHEMA_VERSION
    json.dumps(registry_as_dict(), allow_nan=False)

    required = {
        "grood_suntay_floating_axis",
        "newton_euler_balance",
        "lagrange_generalized_loads",
        "static_muscle_optimization",
        "hill_muscle_actuator",
        "hertz_contact",
        "darcy_flow",
        "biphasic_consolidation_scale",
        "quasi_linear_viscoelasticity",
        "goh_hyperelastic_energy",
        "bone_mechanostat",
        "micropipette_aspiration",
        "standard_linear_solid",
        "elastic_indentation",
        "finite_growth_kinematics",
        "mechanosensitive_channel_logistic",
    }
    assert required <= {model.model_id for model in models}


def test_registry_code_locations_resolve_or_name_versioned_data():
    for model in list_models():
        for location in model.code_locations:
            if location.startswith("data/"):
                assert files("kneemechbridge").joinpath("model_registry.json").is_file()
            else:
                value = _resolve_code_location(location)
                assert value is not None
                assert callable(value) or inspect.isclass(value) or isinstance(value, object)


def test_output_lookup_and_unknown_model():
    pressure_models = models_for_output("mean_contact_pressure_mpa")
    assert [model.model_id for model in pressure_models] == ["reduced_tissue_load_sharing"]
    with pytest.raises(KeyError, match="Unknown model id"):
        get_model("not_a_model")


def test_critical_dois_are_attached_to_the_correct_models():
    grood_dois = {reference.doi for reference in get_model("grood_suntay_floating_axis").references}
    biphasic_dois = {
        reference.doi for reference in get_model("biphasic_consolidation_scale").references
    }
    goh_dois = {reference.doi for reference in get_model("goh_hyperelastic_energy").references}

    assert grood_dois == {"10.1115/1.3138397"}
    assert "10.1115/1.3138202" not in grood_dois
    assert biphasic_dois == {"10.1115/1.3138202"}
    assert "10.1098/rsif.2005.0073" in goh_dois


def test_every_model_has_interpretive_traceability_fields():
    for model in list_models():
        assert model.code_locations
        assert model.inputs
        assert model.outputs
        assert model.assumptions
        assert model.validity_domain
        assert model.validation_anchor
        assert model.original_reference
