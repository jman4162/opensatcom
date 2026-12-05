"""Golden test vectors for propagation models."""

import pytest

from opensatcom.core.models import PropagationConditions
from opensatcom.propagation.gas import GaseousAbsorptionP676
from opensatcom.propagation.rain import RainAttenuationP618
from opensatcom.propagation.scintillation import ScintillationLoss


@pytest.mark.golden
class TestPropagationGolden:
    def test_rain_12ghz_30deg_25mm(self) -> None:
        """P.618-13: 12 GHz, 30 deg, R0.01 = 25 mm/h, p = 1 %, 45 deg N, sea level."""
        model = RainAttenuationP618(rain_rate_mm_per_hr=25.0, availability_target=0.99)
        cond = PropagationConditions()
        loss = model.total_path_loss_db(12e9, 30.0, 1e6, cond)
        assert loss == pytest.approx(0.4103, abs=0.002)

    def test_gas_20ghz_45deg(self) -> None:
        """P.676-10 Annex 2: 20 GHz, 45 deg, standard atmosphere (zenith 0.257 dB)."""
        model = GaseousAbsorptionP676(water_vapor_density_g_m3=7.5)
        cond = PropagationConditions()
        loss = model.total_path_loss_db(20e9, 45.0, 1e6, cond)
        assert loss == pytest.approx(0.3629, abs=0.002)

    def test_scintillation_12ghz_30deg(self) -> None:
        """P.618-13 2.4.1: 12 GHz, 30 deg, p = 1 %, D = 1 m, eta = 0.5, N_wet = 50."""
        model = ScintillationLoss(availability_target=0.99)
        cond = PropagationConditions()
        loss = model.total_path_loss_db(12e9, 30.0, 1e6, cond)
        assert loss == pytest.approx(0.2472, abs=0.002)
