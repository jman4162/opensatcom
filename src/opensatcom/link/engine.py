"""Default link budget engine."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from opensatcom.core.constants import BOLTZMANN_DBW_PER_K_HZ
from opensatcom.core.models import LinkInputs, LinkOutputs, PropagationConditions, Terminal
from opensatcom.core.units import lin_to_db10, w_to_dbw
from opensatcom.link.polarization import polarization_loss_db

# Polarization tilt relative to the horizontal used by ITU-R P.838.
_POLARIZATION_TILT_DEG = {"H": 0.0, "V": 90.0, "RHCP": 45.0, "LHCP": 45.0}


def ground_terminal(inputs: LinkInputs) -> Terminal:
    """The ground end of the link: the receiver on a downlink, the transmitter
    on an uplink, otherwise the lower of the two terminals.

    Parameters
    ----------
    inputs : LinkInputs
        Link configuration.

    Returns
    -------
    Terminal
        The ground terminal.
    """
    direction = inputs.scenario.direction.lower()
    if direction == "downlink":
        return inputs.rx_terminal
    if direction == "uplink":
        return inputs.tx_terminal
    return min((inputs.tx_terminal, inputs.rx_terminal), key=lambda t: t.alt_m)


def _with_station(cond: PropagationConditions, inputs: LinkInputs) -> PropagationConditions:
    """Fill unset station and polarization fields from the link geometry."""
    ground = ground_terminal(inputs)
    tilt = _POLARIZATION_TILT_DEG.get(inputs.scenario.polarization.upper())
    return replace(
        cond,
        station_lat_deg=cond.station_lat_deg
        if cond.station_lat_deg is not None
        else ground.lat_deg,
        station_alt_m=cond.station_alt_m if cond.station_alt_m is not None else ground.alt_m,
        polarization_tilt_deg=cond.polarization_tilt_deg
        if cond.polarization_tilt_deg is not None
        else tilt,
    )


class DefaultLinkEngine:
    """Snapshot link budget engine following spec Section 12.

    Computes EIRP, G/T, C/N0, Eb/N0, and margin for a single time instant.
    Optionally computes throughput when a modem model is attached to
    ``LinkInputs``.

    Examples
    --------
    >>> engine = DefaultLinkEngine()
    >>> result = engine.evaluate_snapshot(30.0, 0.0, range_m, link_inputs, cond)
    >>> result.margin_db
    12.34
    """

    def evaluate_snapshot(
        self,
        elev_deg: float,
        az_deg: float,
        range_m: float,
        inputs: LinkInputs,
        cond: PropagationConditions,
        t_s: float | None = None,
    ) -> LinkOutputs:
        """Evaluate a snapshot link budget.

        Parameters
        ----------
        elev_deg : float
            Elevation angle from the receive terminal to the transmit
            terminal, in degrees.
        az_deg : float
            Azimuth angle in degrees.
        range_m : float
            Slant range between terminals in metres.
        inputs : LinkInputs
            Complete link configuration (terminals, antennas, propagation,
            RF chain, and optional modem).
        cond : PropagationConditions
            Environmental / atmospheric conditions.
        t_s : float or None, optional
            Simulation time in seconds. With a modem attached, a time stamp
            routes ModCod selection through the stateful ACM policy
            (hysteresis and hold time); None selects the most efficient
            supported ModCod and leaves the policy's state alone.

        Returns
        -------
        LinkOutputs
            Full link budget results including EIRP, G/T, C/N0, Eb/N0,
            margin, optional throughput, and an itemised breakdown dict.
        """
        sc = inputs.scenario
        rf = inputs.rf_chain
        cond = _with_station(cond, inputs)

        # 1. TX power
        tx_power_dbw = w_to_dbw(rf.tx_power_w)
        tx_losses_db = rf.tx_losses_db

        # 2. TX antenna gain
        theta = np.array([elev_deg])
        phi = np.array([az_deg])
        tx_gain_dbi = float(inputs.tx_antenna.gain_dbi(theta, phi, sc.freq_hz)[0])

        # 3. EIRP
        eirp_dbw = tx_power_dbw - tx_losses_db + tx_gain_dbi

        # 4. Path loss (total from propagation model)
        path_loss_db = inputs.propagation.total_path_loss_db(sc.freq_hz, elev_deg, range_m, cond)

        # 4a. Per-component losses for breakdown
        from opensatcom.propagation.composite import CompositePropagation

        component_losses: dict[str, float] = {}
        if isinstance(inputs.propagation, CompositePropagation):
            component_losses = inputs.propagation.per_component_losses_db(
                sc.freq_hz, elev_deg, range_m, cond
            )

        # 4b. Polarization mismatch loss
        tx_pol = sc.polarization
        rx_pol = getattr(sc, "rx_polarization", None) or tx_pol
        pol_loss_db = polarization_loss_db(tx_pol, rx_pol)

        # 5. RX antenna gain
        rx_gain_dbi = float(inputs.rx_antenna.gain_dbi(theta, phi, sc.freq_hz)[0])

        # 6. System noise temperature
        # Use terminal system_noise_temp_k if set, else rf.rx_noise_temp_k
        rx_terminal = inputs.rx_terminal
        if rx_terminal.system_noise_temp_k is not None:
            tsys_k = rx_terminal.system_noise_temp_k
        else:
            tsys_k = rf.rx_noise_temp_k

        # 7. G/T
        gt_dbk = rx_gain_dbi - lin_to_db10(tsys_k)

        # 8. C/N0 = EIRP - path_loss - pol_loss + G/T - k_boltzmann
        cn0_dbhz = eirp_dbw - path_loss_db - pol_loss_db + gt_dbk - BOLTZMANN_DBW_PER_K_HZ

        # 9. Modem: ModCod selection on Es/N0, then Eb/N0 at the
        #    selected ModCod's information rate. One selection per snapshot.
        data_rate_bps = sc.bandwidth_hz
        throughput_mbps: float | None = None
        selected_modcod: str | None = None
        modem_breakdown: dict[str, float] = {}
        if inputs.modem is not None:
            modem_result = inputs.modem.evaluate(cn0_dbhz, sc.bandwidth_hz, t_s)
            data_rate_bps = float(modem_result["info_rate_bps"])
            throughput_mbps = float(modem_result["throughput_mbps"])
            selected_modcod = str(modem_result["selected_modcod"])
            modem_breakdown = {
                "esn0_db": float(modem_result["esn0_db"]),
                "esn0_margin_db": float(modem_result["esn0_margin_db"]),
                "bler_est": float(modem_result["bler_est"]),
                "throughput_mbps": throughput_mbps,
            }

        ebn0_db = cn0_dbhz - lin_to_db10(data_rate_bps)

        # 10. Margin calculation
        if sc.required_metric == "ebn0_db":
            margin_db = ebn0_db - sc.required_value
        elif sc.required_metric == "cn0_dbhz":
            margin_db = cn0_dbhz - sc.required_value
        else:
            margin_db = ebn0_db - sc.required_value

        # 12. Itemized breakdown dict
        breakdown: dict[str, float] = {
            "tx_power_dbw": tx_power_dbw,
            "tx_losses_db": tx_losses_db,
            "tx_antenna_gain_dbi": tx_gain_dbi,
            "eirp_dbw": eirp_dbw,
            "fspl_db": component_losses.get("fspl_db", path_loss_db),
            "rain_attenuation_db": component_losses.get("rain_attenuation_db", 0.0),
            "gaseous_absorption_db": component_losses.get("gaseous_absorption_db", 0.0),
            "scintillation_db": component_losses.get("scintillation_db", 0.0),
            "total_path_loss_db": path_loss_db,
            "polarization_loss_db": pol_loss_db,
            "rx_antenna_gain_dbi": rx_gain_dbi,
            "rx_system_temp_k": tsys_k,
            "gt_dbk": gt_dbk,
            "cn0_dbhz": cn0_dbhz,
            "data_rate_bps": data_rate_bps,
            "ebn0_db": ebn0_db,
            "margin_db": margin_db,
            **modem_breakdown,
        }

        return LinkOutputs(
            eirp_dbw=eirp_dbw,
            gt_dbk=gt_dbk,
            path_loss_db=path_loss_db,
            cn0_dbhz=cn0_dbhz,
            ebn0_db=ebn0_db,
            margin_db=margin_db,
            throughput_mbps=throughput_mbps,
            breakdown=breakdown,
            selected_modcod=selected_modcod,
        )
