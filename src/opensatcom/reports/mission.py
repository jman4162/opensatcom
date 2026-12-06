"""Mission/time-series HTML report generation."""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path
from typing import Any

import numpy as np

from opensatcom import __version__


def render_mission_report(
    summary: dict[str, float],
    times_s: np.ndarray,
    margin_db: np.ndarray,
    elev_deg: np.ndarray,
    outages_mask: np.ndarray,
    config: dict[str, Any],
    output_path: str | Path,
    plots_dir: str | Path | None = None,
    doppler_hz: np.ndarray | None = None,
    include_plots: bool = True,
) -> Path:
    """Generate standalone HTML report for a mission simulation.

    Parameters
    ----------
    summary : dict of str to float
        Scalar summary metrics (availability, margin stats, etc.).
    times_s : numpy.ndarray
        Time stamps in seconds, shape ``(N,)``.
    margin_db : numpy.ndarray
        Link margin time series in dB, shape ``(N,)``.
    elev_deg : numpy.ndarray
        Elevation angles in degrees, shape ``(N,)``.
    outages_mask : numpy.ndarray
        Boolean outage mask, shape ``(N,)``.
    config : dict
        Raw config dictionary for metadata display.
    output_path : str or Path
        File path for the generated HTML report.
    plots_dir : str, Path, or None
        Optional directory to save static plot images alongside the report.
    doppler_hz : numpy.ndarray or None
        Doppler shift time series in Hz. If provided, included in the report.
    include_plots : bool
        Render the plots (embedded and in ``plots_dir``). False gives a
        tables-only report and writes no images.

    Returns
    -------
    Path
        Path to the written HTML file.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_path = Path(output_path)

    # Generate plots
    plots_html = ""
    plotly_html = ""

    valid = ~outages_mask

    if include_plots:
        # Margin vs time
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(times_s[valid], margin_db[valid], "b-", linewidth=1.5, label="Margin")
        if np.any(outages_mask):
            ax.axhspan(-100, 0, alpha=0.1, color="red", label="Outage region")
        ax.axhline(0, color="red", linestyle="--", alpha=0.5)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Margin (dB)")
        ax.set_title("Link Margin vs Time")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        if plots_dir:
            plots_dir = Path(plots_dir)
            plots_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(plots_dir / "margin_vs_time.png", dpi=100)
        plt.close(fig)
        margin_b64 = base64.b64encode(buf.getvalue()).decode()
        plots_html += f'<img src="data:image/png;base64,{margin_b64}" alt="Margin vs Time">\n'

        # Elevation vs time
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(times_s, elev_deg, "g-", linewidth=1.5)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Elevation (deg)")
        ax.set_title("Elevation vs Time")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        if plots_dir:
            fig.savefig(plots_dir / "elevation_vs_time.png", dpi=100)
        plt.close(fig)
        elev_b64 = base64.b64encode(buf.getvalue()).decode()
        plots_html += f'<img src="data:image/png;base64,{elev_b64}" alt="Elevation vs Time">\n'

        # Doppler vs time (if available)
        if doppler_hz is not None and len(doppler_hz) > 0:
            fig, ax = plt.subplots(figsize=(10, 4))
            doppler_khz = doppler_hz / 1000.0
            ax.plot(times_s[valid], doppler_khz[valid], "m-", linewidth=1.5)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Doppler Shift (kHz)")
            ax.set_title("Doppler Shift vs Time")
            ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()

            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=100)
            if plots_dir:
                fig.savefig(plots_dir / "doppler_vs_time.png", dpi=100)
            plt.close(fig)
            doppler_b64 = base64.b64encode(buf.getvalue()).decode()
            plots_html += f'<img src="data:image/png;base64,{doppler_b64}" alt="Doppler vs Time">\n'

        # Optional Plotly interactive plots
        try:
            from opensatcom.viz.timeline import plot_elevation_profile, plot_link_margin_timeline

            fig_margin = plot_link_margin_timeline(times_s, margin_db, outages_mask)
            plotly_html += "<h2>Interactive Plots</h2>\n"
            plotly_html += fig_margin.to_html(include_plotlyjs="cdn", full_html=False)
            fig_elev = plot_elevation_profile(times_s, elev_deg)
            plotly_html += fig_elev.to_html(include_plotlyjs=False, full_html=False)
        except ImportError:
            pass  # plotly not installed, skip interactive plots

    # Summary table
    summary_rows = ""
    for key, val in summary.items():
        if "availability" in key or key == "visibility":
            summary_rows += f"<tr><td>{html.escape(key)}</td><td>{val:.4f}</td></tr>\n"
        else:
            summary_rows += f"<tr><td>{html.escape(key)}</td><td>{val:.2f}</td></tr>\n"

    # Add Doppler summary if available
    if doppler_hz is not None:
        valid_doppler = doppler_hz[valid]
        if len(valid_doppler) > 0:
            d_min = float(np.min(valid_doppler))
            d_max = float(np.max(valid_doppler))
            summary_rows += f"<tr><td>doppler_hz_min</td><td>{d_min:.1f}</td></tr>\n"
            summary_rows += f"<tr><td>doppler_hz_max</td><td>{d_max:.1f}</td></tr>\n"

    avail = summary.get("availability", 0.0)
    avail_color = "#2e7d32" if avail >= 0.99 else "#e65100" if avail >= 0.95 else "#c62828"

    page = f"""<!DOCTYPE html>
<html>
<head>
<title>OpenSatCom Mission Report</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       max-width: 900px; margin: 40px auto; padding: 0 20px; color: #333; }}
h1 {{ color: #1565c0; }}
table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
th, td {{ border: 1px solid #ddd; padding: 8px 12px; text-align: left; }}
th {{ background: #f5f5f5; }}
img {{ max-width: 100%; margin: 10px 0; }}
.avail {{ font-size: 1.4em; font-weight: bold; color: {avail_color}; }}
.footer {{ margin-top: 40px; font-size: 0.85em; color: #888; }}
</style>
</head>
<body>
<h1>Mission Simulation Report</h1>
<p class="avail">Availability: {avail:.2%}</p>

<h2>Summary Metrics</h2>
<table>
<tr><th>Metric</th><th>Value</th></tr>
{summary_rows}
</table>

<h2>Time-Series Plots</h2>
{plots_html}

{plotly_html}

<div class="footer">
Generated by OpenSatCom v{html.escape(__version__)}
</div>
</body>
</html>"""

    output_path.write_text(page)
    return output_path
