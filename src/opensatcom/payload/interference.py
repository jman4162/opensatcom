"""Inter-beam interference model for multi-beam payloads."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from opensatcom.core.constants import BOLTZMANN_DBW_PER_K_HZ
from opensatcom.core.models import PropagationConditions, Terminal
from opensatcom.core.protocols import AntennaModel
from opensatcom.core.units import db10_to_lin, lin_to_db10
from opensatcom.link.engine import station_conditions
from opensatcom.link.geometry import elevation_from_off_nadir_and_range
from opensatcom.link.polarization import polarization_loss_db
from opensatcom.payload.beamset import BeamSet

if TYPE_CHECKING:
    from opensatcom.modem.modem import ModemModel


@dataclass(frozen=True)
class InterferenceResult:
    """Result of an interference evaluation at a single point.

    Interference and noise are summed in the linear domain. Interference
    is treated as additional Gaussian noise, so Eb/N0, the margin and the
    throughput are computed from C/(N0 + I0).

    Parameters
    ----------
    serving_beam_id : str
        Identifier of the beam serving this point.
    signal_dbw : float
        Received signal power from the serving beam in dBW.
    interference_dbw : float
        Total co-channel interference power from non-serving beams in dBW.
    noise_dbw : float
        Thermal noise power in dBW.
    cnir_db : float
        Carrier-to-noise-plus-interference ratio C/(N+I) in dB.
    sinr_db : float
        Carrier-to-interference ratio C/I in dB (inf when no interference).
    cn0_dbhz : float
        Thermal carrier-to-noise-density ratio C/N0 in dB-Hz.
    ebn0_db : float
        Energy per bit over noise plus interference density, Eb/(N0+I0),
        in dB, at the modem's information rate (or the scenario data rate,
        else the bandwidth).
    margin_db : float
        Margin against the scenario requirement, with interference, in dB.
    throughput_mbps : float or None
        Throughput from the modem at C/(N0+I0), or None without a modem.
    cn0i_dbhz : float
        C/(N0+I0) in dB-Hz.
    ground_elev_deg : float
        Elevation of the satellite seen from the point (used for
        propagation).
    range_m : float
        Slant range to the point in metres.
    selected_modcod : str or None
        ModCod chosen by the modem, or None.
    """

    serving_beam_id: str
    signal_dbw: float
    interference_dbw: float
    noise_dbw: float
    cnir_db: float
    sinr_db: float
    cn0_dbhz: float
    ebn0_db: float
    margin_db: float
    throughput_mbps: float | None = None
    cn0i_dbhz: float = math.nan
    ground_elev_deg: float = math.nan
    range_m: float = math.nan
    selected_modcod: str | None = None


class SimpleInterferenceModel:
    """Evaluate signal, interference, and noise for a multi-beam payload.

    For a victim at a payload grid offset, with the serving beam's
    polarization as its own:

    1. Signal C = serving beam EIRP toward the victim / path loss * G_rx.
    2. Interference I = sum over the other beams on the same channel of
       their EIRP toward the victim / path loss * G_rx, reduced by the
       polarization coupling (``cross_pol_isolation_db`` for a cross-polar
       interferer, 3 dB between circular and linear).
    3. Noise N = k T_sys B.
    4. C/I, C/(N+I), and Eb/(N0+I0) and the margin from C/(N0+I0).

    Every beam's EIRP is reduced by ``rf_chain.tx_losses_db``. Path loss is
    common to all beams (one satellite, one path). The victim's antenna
    tracks the satellite (gain at its boresight).

    Parameters
    ----------
    cross_pol_isolation_db : float, optional
        Isolation between orthogonal polarizations, in dB (default 25).
    """

    def __init__(self, cross_pol_isolation_db: float = 25.0) -> None:
        self.cross_pol_isolation_db = cross_pol_isolation_db

    def evaluate(
        self,
        beamset: BeamSet,
        serving_beam_id: str,
        victim_az_deg: float,
        victim_el_deg: float,
        range_m: float,
        rx_antenna: AntennaModel,
        rx_terminal: Terminal,
        cond: PropagationConditions,
        ground_elev_deg: float | None = None,
        modem: ModemModel | None = None,
    ) -> InterferenceResult:
        """Evaluate interference at a single victim location.

        Parameters
        ----------
        beamset : BeamSet
            The multi-beam payload containing all beams.
        serving_beam_id : str
            Identifier of the beam serving this victim.
        victim_az_deg, victim_el_deg : float
            Victim direction as a payload grid offset from nadir, in
            degrees (see :mod:`opensatcom.antenna.angles`).
        range_m : float
            Slant range to the victim in meters.
        rx_antenna : AntennaModel
            Victim's receive antenna model (evaluated at its boresight).
        rx_terminal : Terminal
            Victim terminal (system noise temperature and height).
        cond : PropagationConditions
            Propagation conditions for path loss evaluation.
        ground_elev_deg : float or None, optional
            Elevation of the satellite seen from the victim, for the
            propagation model. None derives it from the off-nadir angle
            ``hypot(az, el)`` and ``range_m``.
        modem : ModemModel or None, optional
            Modem for throughput and ModCod selection at C/(N0+I0).

        Returns
        -------
        InterferenceResult
            Signal, interference and noise powers, C/I, C/(N+I), C/N0,
            Eb/(N0+I0), margin and, with a modem, throughput.

        Raises
        ------
        ValueError
            If the scenario requires throughput and no modem is given.
        """
        sc = beamset.scenario
        rf = beamset.rf_chain
        serving_beam = beamset.get_beam(serving_beam_id)

        if ground_elev_deg is None:
            ground_elev_deg = elevation_from_off_nadir_and_range(
                math.hypot(victim_az_deg, victim_el_deg), range_m, rx_terminal.alt_m
            )

        rx_pol = serving_beam.polarization or sc.polarization
        # Rain height, latitude terms and tilt come from the victim station
        # and the serving beam's polarization, as in the link engine.
        cond = station_conditions(cond, rx_terminal, rx_pol)

        # Path loss (same for all beams — same satellite)
        path_loss_db = beamset.propagation.total_path_loss_db(
            sc.freq_hz, ground_elev_deg, range_m, cond
        )
        path_loss_lin = db10_to_lin(path_loss_db)

        # RX antenna gain: the ground antenna tracks the satellite.
        rx_gain_dbi = float(rx_antenna.gain_dbi(np.array([0.0]), np.array([0.0]), sc.freq_hz)[0])
        rx_gain_lin = db10_to_lin(rx_gain_dbi)

        def received_w(beam_eirp_dbw: float, coupling_loss_db: float = 0.0) -> float:
            eirp = beam_eirp_dbw - rf.tx_losses_db - coupling_loss_db
            return db10_to_lin(eirp) / path_loss_lin * rx_gain_lin

        c_w = received_w(serving_beam.eirp_toward_dbw(victim_az_deg, victim_el_deg, sc.freq_hz))

        # Interference from co-channel beams (sum in linear watts)
        i_total_w = 0.0
        for beam in beamset:
            if beam.beam_id == serving_beam_id or beam.channel != serving_beam.channel:
                continue
            coupling_db = polarization_loss_db(
                beam.polarization or sc.polarization, rx_pol, self.cross_pol_isolation_db
            )
            i_total_w += received_w(
                beam.eirp_toward_dbw(victim_az_deg, victim_el_deg, sc.freq_hz), coupling_db
            )

        # Noise power N = k T_sys B
        tsys_k = (
            rx_terminal.system_noise_temp_k
            if rx_terminal.system_noise_temp_k is not None
            else rf.rx_noise_temp_k
        )
        k_b_lin = db10_to_lin(BOLTZMANN_DBW_PER_K_HZ)  # W/(K·Hz)
        n0_w_per_hz = k_b_lin * tsys_k
        n_w = n0_w_per_hz * sc.bandwidth_hz

        signal_dbw = lin_to_db10(c_w)
        interference_dbw = lin_to_db10(i_total_w) if i_total_w > 0 else -math.inf
        noise_dbw = lin_to_db10(n_w)
        cnir_db = lin_to_db10(c_w / (n_w + i_total_w))
        sinr_db = lin_to_db10(c_w / i_total_w) if i_total_w > 0 else math.inf
        cn0_dbhz = lin_to_db10(c_w / n0_w_per_hz)
        cn0i_dbhz = cnir_db + lin_to_db10(sc.bandwidth_hz)

        throughput_mbps: float | None = None
        selected_modcod: str | None = None
        if modem is not None:
            res = modem.evaluate(cn0i_dbhz, sc.bandwidth_hz)
            throughput_mbps = float(res["throughput_mbps"])
            selected_modcod = str(res["selected_modcod"])
            data_rate_bps = float(res["info_rate_bps"])
        elif sc.data_rate_bps is not None:
            data_rate_bps = sc.data_rate_bps
        else:
            data_rate_bps = sc.bandwidth_hz
        ebn0_db = cn0i_dbhz - lin_to_db10(data_rate_bps)

        if sc.required_metric == "ebn0_db":
            margin_db = ebn0_db - sc.required_value
        elif sc.required_metric == "cn0_dbhz":
            margin_db = cn0i_dbhz - sc.required_value
        else:  # throughput_mbps
            if throughput_mbps is None:
                raise ValueError("required_metric 'throughput_mbps' needs a modem")
            margin_db = (
                10.0 * math.log10(throughput_mbps / sc.required_value)
                if throughput_mbps > 0.0
                else -math.inf
            )

        return InterferenceResult(
            serving_beam_id=serving_beam_id,
            signal_dbw=signal_dbw,
            interference_dbw=interference_dbw,
            noise_dbw=noise_dbw,
            cnir_db=cnir_db,
            sinr_db=sinr_db,
            cn0_dbhz=cn0_dbhz,
            ebn0_db=ebn0_db,
            margin_db=margin_db,
            throughput_mbps=throughput_mbps,
            cn0i_dbhz=cn0i_dbhz,
            ground_elev_deg=ground_elev_deg,
            range_m=range_m,
            selected_modcod=selected_modcod,
        )
