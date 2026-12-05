"""Golden test vectors for modem/DVB-S2 module."""

import pytest

from opensatcom.modem.dvbs2 import get_dvbs2_modcod_table, get_dvbs2_performance_curves


@pytest.mark.golden
class TestModemGolden:
    def test_qpsk_12_required_ebn0(self) -> None:
        """QPSK 1/2 needs Es/N0 1.00 dB at PER 1e-7 (ETSI EN 302 307-1
        Table 13), i.e. Eb/N0 1.00 dB since it carries one bit per symbol.
        At PER 1e-5 the 0.4 dB waterfall puts it 0.095 dB lower."""
        curves = get_dvbs2_performance_curves()
        assert curves["QPSK_1/2"].required_ebn0_db(1e-7) == pytest.approx(1.00, abs=1e-6)
        assert curves["QPSK_1/2"].required_ebn0_db(1e-5) == pytest.approx(0.905, abs=0.002)

    def test_16apsk_34_throughput(self) -> None:
        """16APSK 3/4 at 36 MHz: 4 bits x 3/4 / (1 + 0.2 rolloff) = 2.5 b/s/Hz, 90 Mbps."""
        table = get_dvbs2_modcod_table()
        mc = next(m for m in table if m.name == "16APSK_3/4")
        spec_eff = mc.net_spectral_eff_bps_per_hz()
        bw_hz = 36e6
        throughput_mbps = spec_eff * bw_hz / 1e6
        assert spec_eff == pytest.approx(2.5, abs=0.01)
        assert throughput_mbps == pytest.approx(90.0, abs=0.5)
