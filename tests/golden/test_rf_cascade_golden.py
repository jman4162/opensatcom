"""Golden tests for CascadedRFChain, worked by hand with the Friis formula."""

import pytest

from opensatcom.rf.cascade import CascadedRFChain, RFStage


class TestRFCascadeGolden:
    def test_typical_rx_chain_noise_temp(self) -> None:
        """4-stage Rx chain noise temperature (Friis, T0 = 290 K).

        LNA(G=25,NF=0.5) → BPF(G=-1,NF=1) → Mixer(G=-6,NF=6) → IF(G=30,NF=4)
        T = 35.39 + 75.09/316.2 + 864.5/251.2 + 438.4/63.10
          = 35.39 + 0.24 + 3.44 + 6.95 = 46.02 K; NF = 10 log10(1 + T/290)
          = 0.64 dB; gain 25 - 1 - 6 + 30 = 48 dB.
        """
        stages = [
            RFStage(name="LNA", gain_db=25.0, nf_db=0.5),
            RFStage(name="BPF", gain_db=-1.0, nf_db=1.0),
            RFStage(name="Mixer", gain_db=-6.0, nf_db=6.0),
            RFStage(name="IF_Amp", gain_db=30.0, nf_db=4.0),
        ]
        chain = CascadedRFChain(stages)
        assert chain.cascaded_noise_temp_k() == pytest.approx(46.01, abs=0.5)
        assert chain.total_gain_db() == pytest.approx(48.0, abs=0.01)
        assert chain.cascaded_nf_db() == pytest.approx(0.65, abs=0.05)

    def test_two_stage_friis(self) -> None:
        """LNA(G=20,NF=1) + Mixer(G=10,NF=10): T = 75.09 + 2610/100 = 101.2 K, NF 1.30 dB."""
        lna = RFStage(name="LNA", gain_db=20.0, nf_db=1.0)
        mixer = RFStage(name="Mixer", gain_db=10.0, nf_db=10.0)
        chain = CascadedRFChain([lna, mixer])
        assert chain.cascaded_nf_db() == pytest.approx(1.30, abs=0.05)
        assert chain.cascaded_noise_temp_k() == pytest.approx(101.2, abs=1.0)
