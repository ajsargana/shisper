from app.ingestion.lithology import LITHOLOGY_SUSCEPTIBILITY, lithology_class_to_susceptibility


def test_known_class_returns_defined_score():
    assert lithology_class_to_susceptibility("su") == LITHOLOGY_SUSCEPTIBILITY["su"]
    assert lithology_class_to_susceptibility("pa") == LITHOLOGY_SUSCEPTIBILITY["pa"]


def test_weak_lithology_scores_higher_than_competent_rock():
    # unconsolidated sediment should be rated more hazard-prone than granite.
    assert lithology_class_to_susceptibility("su") > lithology_class_to_susceptibility("pa")


def test_water_ice_nodata_classes_return_none_not_a_guessed_default():
    assert lithology_class_to_susceptibility("wb") is None
    assert lithology_class_to_susceptibility("ig") is None
    assert lithology_class_to_susceptibility("nd") is None


def test_unrecognized_class_returns_none():
    assert lithology_class_to_susceptibility("zz") is None


def test_lookup_is_case_and_whitespace_insensitive():
    assert lithology_class_to_susceptibility(" SU ") == LITHOLOGY_SUSCEPTIBILITY["su"]
