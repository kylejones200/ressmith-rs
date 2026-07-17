import numpy as np
import pandas as pd

import ressmith
from ressmith import dca, native


def test_dropin_import_surface():
    assert ressmith.__version__ == "0.4.0"
    assert callable(ressmith.fit_forecast)
    assert callable(dca.evaluate)
    assert hasattr(ressmith, "native")
    from ressmith.workflows import (
        formation_pressure_study,
        geomechanical_study,
        kick_analysis_study,
        mud_system_study,
    )

    assert callable(mud_system_study)
    assert callable(kick_analysis_study)
    assert callable(geomechanical_study)
    assert callable(formation_pressure_study)


def test_native_source_tree_error_is_clear():
    if native.available():
        return
    try:
        native.linear_ipr(5000.0, 3000.0, 1.0)
    except RuntimeError as exc:
        assert "native engine is not installed" in str(exc)
    else:
        raise AssertionError("native call unexpectedly succeeded without extension")


def test_native_extension_paths_when_available():
    if not native.available():
        return
    assert native.linear_ipr(5000.0, 3000.0, 1.0) == 2000.0
    pvt = native.pvt_properties(5000.0, 200.0, 30.0)
    assert pvt["Bo"] >= 1.0
    relperm = native.oil_water_relative_permeability(np.array([0.2, 0.4, 0.6]))
    assert list(relperm.columns) == ["water_saturation", "krw", "kro"]
    assert native.hydrostatic_pressure(10000.0, 12.0) == 6240.0
    ooip = native.original_oil_in_place(640.0, 50.0, 0.2, 0.7, 1.2)
    assert ooip > 0
    kick = native.kick_analysis_study(20.0, 200.0, 10.0, 10000.0)
    assert kick["kill_mud_weight_ppg"] > 10.0


def test_native_fit_forecast_when_available():
    if not native.available():
        return
    dates = pd.date_range("2020-01-01", periods=12, freq="D")
    data = pd.DataFrame({"oil": 1000.0 * np.exp(-0.01 * np.arange(12))}, index=dates)
    result = native.fit_forecast(data, "arps_exponential", horizon=6)
    assert len(result.forecast) == 6
    assert result.params["qi"] > 0
