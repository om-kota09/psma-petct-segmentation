"""Self-contained HTML report for one petct-predict run.

The page has no external assets: the MIP figure is an inlined PNG and the only
script is a few lines that sort the lesion table. Nothing here reads DICOM
headers, so no patient identifiers can reach the page.
"""

import base64
import html
import io

import numpy as np
import SimpleITK as sitk
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

SUV_WINDOW = (0.0, 10.0)
ACCENT = "#d9480f"
MAX_NUMBERED = 20


def projections(suv, labels):
    """Coronal and sagittal maximum-intensity projections in LPS order.

    Returns (coronal_suv, coronal_mask, sagittal_suv, sagittal_mask, spacing_xyz).
    Rows run foot to head; coronal columns run patient right to left, sagittal
    columns anterior to posterior.
    """
    suv = sitk.DICOMOrient(sitk.Cast(suv, sitk.sitkFloat32), "LPS")
    labels = sitk.DICOMOrient(labels, "LPS")
    s = sitk.GetArrayFromImage(suv)
    m = sitk.GetArrayFromImage(labels)
    return s.max(axis=1), m.max(axis=1), s.max(axis=2), m.max(axis=2), suv.GetSpacing()


def _panel(ax, image, mask, dx, dz, title):
    nz, nx = image.shape
    extent = (0, nx * dx, 0, nz * dz)
    ax.imshow(
        image,
        cmap="gray_r",
        vmin=SUV_WINDOW[0],
        vmax=SUV_WINDOW[1],
        origin="lower",
        extent=extent,
        interpolation="bilinear",
    )
    positive = (mask > 0).astype(float)
    if positive.any():
        x = (np.arange(nx) + 0.5) * dx
        z = (np.arange(nz) + 0.5) * dz
        ax.contourf(x, z, positive, levels=[0.5, 1.5], colors=[ACCENT], alpha=0.2)
        ax.contour(x, z, positive, levels=[0.5], colors=[ACCENT], linewidths=0.9)
        for label in np.unique(mask[mask > 0])[:MAX_NUMBERED]:
            rows, cols = np.nonzero(mask == label)
            if not rows.size:
                continue  # hidden behind a larger label in this projection
            ax.annotate(
                str(int(label)),
                ((cols.mean() + 0.5) * dx, (rows.max() + 1.5) * dz),
                color=ACCENT,
                fontsize=7,
                fontweight="bold",
                ha="center",
                va="bottom",
            )
    ax.set_title(title, fontsize=10, color="#343a40", loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def mip_png(suv, labels, title=None, dpi=110):
    """PNG bytes with coronal and sagittal SUV MIPs, predicted components outlined."""
    coronal, coronal_mask, sagittal, sagittal_mask, (dx, dy, dz) = projections(suv, labels)
    widths = [coronal.shape[1] * dx, sagittal.shape[1] * dy]
    height = coronal.shape[0] * dz
    scale = 6.5 / max(height, 1.0)
    figure = Figure(
        figsize=(max(sum(widths) * scale + 0.6, 4.0), height * scale + (0.9 if title else 0.5)),
        dpi=dpi,
        facecolor="white",
    )
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, gridspec_kw={"width_ratios": widths})
    _panel(axes[0], coronal, coronal_mask, dx, dz, "Coronal MIP (patient right on left)")
    _panel(axes[1], sagittal, sagittal_mask, dy, dz, "Sagittal MIP (anterior on left)")
    if title:
        figure.suptitle(title, fontsize=11, color="#212529")
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", facecolor="white")
    return buffer.getvalue()


COLUMNS = (
    ("label", "Label", "{:d}"),
    ("volume_ml", "Volume (mL)", "{:.2f}"),
    ("suv_max", "SUVmax", "{:.2f}"),
    ("suv_mean", "SUVmean", "{:.2f}"),
    ("suv_peak", "SUVpeak", "{:.2f}"),
    ("total_lesion_uptake", "TLU (SUV&middot;mL)", "{:.2f}"),
    ("region", "Body band", "{}"),
    ("bone", "Bone", "{}"),
    ("centroid_x_mm", "x (mm)", "{:.1f}"),
    ("centroid_y_mm", "y (mm)", "{:.1f}"),
    ("centroid_z_mm", "z (mm)", "{:.1f}"),
)

STYLE = """
:root { --bg:#f6f7f9; --card:#fff; --ink:#1d2329; --muted:#5c6670; --line:#e3e6ea;
  --accent:%(accent)s; --warn-bg:#fff4e0; --warn-ink:#6b3a00; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); line-height:1.5;
  font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif; }
main { max-width:1120px; margin:0 auto; padding:40px 24px 64px; }
h1 { font-size:26px; margin:0 0 4px; letter-spacing:-0.01em; }
h2 { font-size:17px; margin:0 0 16px; }
.sub { color:var(--muted); margin:0 0 24px; }
.notice { background:var(--warn-bg); color:var(--warn-ink); border-radius:10px;
  padding:12px 16px; font-weight:600; margin-bottom:28px; }
section { background:var(--card); border:1px solid var(--line); border-radius:14px;
  padding:24px; margin-bottom:24px; }
.cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:16px; }
.card { border:1px solid var(--line); border-radius:12px; padding:14px 16px; }
.card .v { font-size:24px; font-weight:650; font-variant-numeric:tabular-nums; }
.card .k { color:var(--muted); font-size:13px; }
figure { margin:0; }
figure img { max-width:100%%; max-height:760px; width:auto; height:auto;
  display:block; margin:0 auto; }
figcaption { color:var(--muted); font-size:13px; margin-top:10px; }
.swatch { display:inline-block; width:10px; height:10px; border-radius:2px;
  background:var(--accent); vertical-align:baseline; margin-right:4px; }
.scroll { overflow-x:auto; }
table { border-collapse:collapse; width:100%%; font-size:14px; }
th, td { padding:8px 10px; border-bottom:1px solid var(--line); text-align:right;
  white-space:nowrap; font-variant-numeric:tabular-nums; }
th { position:sticky; top:0; background:var(--card); color:var(--muted); font-weight:600;
  cursor:pointer; user-select:none; }
th:hover { color:var(--ink); }
th[aria-sort=ascending]::after { content:" \\25B2"; font-size:10px; }
th[aria-sort=descending]::after { content:" \\25BC"; font-size:10px; }
th.t, td.t { text-align:left; }
tbody tr:hover { background:#f1f3f5; }
.empty { color:var(--muted); text-align:center; padding:24px; }
dl { display:grid; grid-template-columns:max-content 1fr; gap:6px 20px; margin:0; font-size:14px; }
dt { color:var(--muted); }
dd { margin:0; word-break:break-all; }
footer { color:var(--muted); font-size:13px; text-align:center; }
"""

SCRIPT = """
document.querySelectorAll("th[data-col]").forEach(function (th) {
  th.addEventListener("click", function () {
    var table = th.closest("table"), body = table.tBodies[0], col = +th.dataset.col;
    var dir = th.getAttribute("aria-sort") === "ascending" ? -1 : 1;
    table.querySelectorAll("th").forEach(function (h) { h.removeAttribute("aria-sort"); });
    th.setAttribute("aria-sort", dir > 0 ? "ascending" : "descending");
    var rows = Array.prototype.slice.call(body.rows);
    rows.sort(function (a, b) {
      var x = a.cells[col].dataset.v, y = b.cells[col].dataset.v;
      var nx = parseFloat(x), ny = parseFloat(y);
      if (!isNaN(nx) && !isNaN(ny)) return dir * (nx - ny);
      return dir * x.localeCompare(y);
    });
    rows.forEach(function (r) { body.appendChild(r); });
  });
});
"""


def _cell(value, fmt):
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "", "&ndash;"
    if isinstance(value, bool):
        value = "yes" if value else "no"
    text = fmt.format(value)
    return html.escape(str(value)), html.escape(text)


def lesion_table(rows):
    head = "".join(
        f'<th scope="col" data-col="{i}" class="{"t" if key in ("region", "bone") else ""}">'
        f"{label}</th>"
        for i, (key, label, _) in enumerate(COLUMNS)
    )
    body = []
    for row in rows:
        cells = []
        for key, _, fmt in COLUMNS:
            sort_value, text = _cell(row.get(key), fmt)
            css = ' class="t"' if key in ("region", "bone") else ""
            cells.append(f'<td{css} data-v="{sort_value}">{text}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    if not body:
        body.append(
            f'<tr><td class="empty" colspan="{len(COLUMNS)}">'
            "No component passed the threshold and filter.</td></tr>"
        )
    return (
        '<div class="scroll"><table><thead><tr>'
        + head
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def _card(value, label):
    return f'<div class="card"><div class="v">{value}</div><div class="k">{label}</div></div>'


def render_html(report, rows, png):
    """The full HTML page as a string. ``report`` is the report.json dict."""
    e = html.escape
    summary = report["summary"]
    model = report["model"]
    flt = report["filter"]
    filter_text = (
        f"SUVmax &ge; {flt['min_suvmax']:g}, volume &ge; {flt['min_volume_ml']:g} mL"
        if flt["enabled"]
        else "off"
    )
    suv_max = summary["max_suv_max"]
    cards = "".join(
        [
            _card(summary["lesion_count"], "Predicted components"),
            _card(f"{summary['total_volume_ml']:.1f}", "Total volume (mL)"),
            _card(f"{summary['total_lesion_uptake']:.1f}", "Total lesion uptake (SUV&middot;mL)"),
            _card("&ndash;" if suv_max is None else f"{suv_max:.1f}", "Highest SUVmax"),
        ]
    )
    provenance = [
        ("Checkpoint", e(model["checkpoint"])),
        ("Checkpoint SHA-256", f"<code>{e(model['sha256'])}</code>"),
        ("Release digest check", "passed" if model["release_verified"] else "not a release file"),
        ("Model epoch", e(str(model["epoch"]))),
        ("Threshold", f"{report['threshold']:g} ({e(report['threshold_source'])})"),
        ("Component filter", filter_text),
        ("Sliding window", f"patch {e(str(model['patch_size']))}, overlap {model['overlap']:g}"),
        ("Input", e(report["input"])),
        ("Native PET grid", e(str(report["native_grid"]["size_xyz"])) + " voxels"),
        ("Model grid (4 mm)", e(str(report["model_grid_size_xyz"])) + " voxels"),
        ("Package version", e(report["package_version"])),
        ("Generated (UTC)", e(report["generated_utc"])),
    ]
    details = "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in provenance)
    image = base64.b64encode(png).decode("ascii")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PET/CT lesion prediction report</title>
<style>{STYLE % {"accent": ACCENT}}</style>
</head>
<body>
<main>
<h1>PET/CT lesion prediction</h1>
<p class="sub">Automatic segmentation by a 3D U-Net (PET + CT). No reference segmentation
was used.</p>
<div class="notice" role="note">{e(report["disclaimer"])} Every component below is a model
output that needs expert review; many may be physiological uptake.</div>
<section aria-label="Summary"><div class="cards">{cards}</div></section>
<section>
<h2>Maximum-intensity projections</h2>
<figure>
<img alt="Coronal and sagittal SUV maximum-intensity projections with predicted components
outlined" src="data:image/png;base64,{image}">
<figcaption>SUV in inverted grey, window {SUV_WINDOW[0]:g} to {SUV_WINDOW[1]:g}.
<span class="swatch"></span>Predicted components, numbered by the label in the table
(largest first; first {MAX_NUMBERED} numbered).</figcaption>
</figure>
</section>
<section>
<h2>Predicted components</h2>
{lesion_table(rows)}
<p class="sub" style="margin:12px 0 0">Body band from CT lung landmarks (approximate,
not organ labels); bone means mean CT &ge; 250 HU. Coordinates are patient LPS in mm.
Click a column to sort.</p>
</section>
<section>
<h2>Provenance</h2>
<dl>{details}</dl>
</section>
<footer>{e(report["disclaimer"])}</footer>
</main>
<script>{SCRIPT}</script>
</body>
</html>
"""
