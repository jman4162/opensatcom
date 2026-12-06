"""Mission report rendering edge cases."""

import numpy as np

from opensatcom.reports.mission import render_mission_report


def test_doppler_summary_renders_without_plots(tmp_path):
    times = np.arange(4, dtype=float)
    outages = np.array([False, True, False, False])
    doppler = np.array([-1000.0, 0.0, 500.0, 2000.0])
    out = render_mission_report(
        summary={"availability": 0.75},
        times_s=times,
        margin_db=np.array([3.0, -1.0, 2.0, 4.0]),
        elev_deg=np.array([10.0, 20.0, 30.0, 40.0]),
        outages_mask=outages,
        config={},
        output_path=tmp_path / "report.html",
        doppler_hz=doppler,
        include_plots=False,
    )
    html = out.read_text()
    # Visible steps only: -1000 .. 2000 Hz (the outage step's 0 Hz is excluded).
    assert "<td>doppler_hz_min</td><td>-1000.0</td>" in html
    assert "<td>doppler_hz_max</td><td>2000.0</td>" in html
