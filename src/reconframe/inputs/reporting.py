from __future__ import annotations

import csv
import html
import json
import statistics
from pathlib import Path
from typing import Any


CSV_FIELDS = [
    "relative_path", "filename", "extension", "sha256", "file_size_bytes", "exact_duplicate_group",
    "decode_success", "decode_error", "image_format", "width", "height", "orientation_corrected_width",
    "orientation_corrected_height", "mode", "channels", "orientation", "capture_datetime", "camera_make",
    "camera_model", "camera_serial_number", "lens_make", "lens_model", "lens_serial", "focal_length_mm",
    "focal_length_35mm_equivalent_mm", "exposure_time_seconds", "f_number", "iso", "exposure_bias_ev",
    "gps_latitude", "gps_longitude", "gps_altitude_m", "focus_variance_of_laplacian",
    "dark_clipped_percent", "highlight_clipped_percent", "mean_luminance", "luminance_standard_deviation",
    "proposed_camera_group", "camera_group_confidence", "metadata_warnings", "camera_group_warnings",
    "physical_aliases", "thumbnail",
]


def _flatten(image: dict[str, Any]) -> dict[str, Any]:
    row = dict(image)
    row.update(image.get("exif") or {})
    row.update(image.get("diagnostics") or {})
    for key in ("metadata_warnings", "camera_group_warnings", "physical_aliases"):
        row[key] = json.dumps(image.get(key) or [], ensure_ascii=False)
    return {key: row.get(key) for key in CSV_FIELDS}


def write_csv(path: Path, images: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(_flatten(image) for image in images)


def _escape(value: Any) -> str:
    return html.escape("—" if value in (None, "") else str(value))


def _stats(values: list[float]) -> str:
    if not values:
        return "No data"
    ordered = sorted(values)
    return (
        f"min {ordered[0]:.3f}; median {statistics.median(ordered):.3f}; "
        f"max {ordered[-1]:.3f}"
    )


def write_html(path: Path, audit: dict[str, Any]) -> None:
    images = audit["images"]
    cards = []
    for image in images:
        preview = (
            f'<img loading="lazy" src="{_escape(image["thumbnail"])}" alt="{_escape(image["relative_path"])}">'
            if image.get("thumbnail")
            else '<div class="missing">Decode failed</div>'
        )
        exif, diagnostics = image.get("exif") or {}, image.get("diagnostics") or {}
        cards.append(
            f"<article>{preview}<h3>{_escape(image['relative_path'])}</h3>"
            f"<dl><dt>Dimensions</dt><dd>{_escape(image.get('orientation_corrected_width'))} × {_escape(image.get('orientation_corrected_height'))}</dd>"
            f"<dt>Camera</dt><dd>{_escape(exif.get('camera_make'))} {_escape(exif.get('camera_model'))}</dd>"
            f"<dt>Lens</dt><dd>{_escape(exif.get('lens_model'))}</dd>"
            f"<dt>Focal length</dt><dd>{_escape(exif.get('focal_length_mm'))} mm</dd>"
            f"<dt>Focus metric</dt><dd>{_escape(diagnostics.get('focus_variance_of_laplacian'))}</dd>"
            f"<dt>Camera group</dt><dd>{_escape(image.get('proposed_camera_group'))}</dd></dl>"
            + (f"<p class='error'>{_escape(image.get('decode_error'))}</p>" if image.get("decode_error") else "")
            + "</article>"
        )
    groups = "".join(
        f"<tr><td>{_escape(group['group_id'])}</td><td>{group['image_count']}</td>"
        f"<td>{_escape(group['confidence'])}</td><td>{_escape('; '.join(group['warnings']))}</td></tr>"
        for group in audit["camera_groups"]
    ) or '<tr><td colspan="4">No groups</td></tr>'
    decoded = [image for image in images if image.get("diagnostics")]
    focus = [float(image["diagnostics"]["focus_variance_of_laplacian"]) for image in decoded]
    dark = [float(image["diagnostics"]["dark_clipped_percent"]) for image in decoded]
    highlight = [float(image["diagnostics"]["highlight_clipped_percent"]) for image in decoded]
    counts = audit["counts"]
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ReconFrame image audit</title><style>
:root{{color-scheme:light dark;font-family:system-ui,sans-serif}}body{{max-width:1400px;margin:auto;padding:1.5rem;line-height:1.4}}
.summary,.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:.8rem}}.stat,article{{border:1px solid #8886;border-radius:.5rem;padding:.8rem}}
.stat strong{{display:block;font-size:1.7rem}}article img,.missing{{width:100%;height:190px;object-fit:contain;background:#7772}}.missing{{display:grid;place-items:center}}
h2{{margin-top:2rem}}h3{{font-size:.9rem;overflow-wrap:anywhere}}dl{{display:grid;grid-template-columns:auto 1fr;gap:.2rem .6rem;font-size:.85rem}}dd{{margin:0;overflow-wrap:anywhere}}
table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #8886;padding:.4rem;text-align:left;vertical-align:top}}.note{{border-left:.3rem solid #d98e04;padding:.7rem 1rem;background:#d98e0418}}.error{{color:#d33}}
</style></head><body><h1>ReconFrame image audit</h1>
<p class="note"><strong>Diagnostic only.</strong> No image is automatically rejected, excluded, moved, or modified.</p>
<p>Source: <code>{_escape(audit['source_root'])}</code><br>Finished: {_escape(audit['finished_at'])}</p>
<div class="summary"><div class="stat"><strong>{counts['discovered_images']}</strong>images</div><div class="stat"><strong>{counts['decoded_images']}</strong>decoded</div>
<div class="stat"><strong>{counts['decode_failures']}</strong>decode failures</div><div class="stat"><strong>{counts['exact_duplicate_groups']}</strong>duplicate groups</div>
<div class="stat"><strong>{counts['proposed_camera_groups']}</strong>camera groups</div></div>
<h2>Image diagnostics</h2><ul><li>Focus variance of Laplacian: {_stats(focus)}</li><li>Dark-clipped pixels (%): {_stats(dark)}</li><li>Highlight-clipped pixels (%): {_stats(highlight)}</li></ul>
<h2>Proposed camera groups</h2><p>{_escape(audit['camera_group_policy'])}</p><table><thead><tr><th>Group</th><th>Images</th><th>Confidence</th><th>Warnings</th></tr></thead><tbody>{groups}</tbody></table>
<h2>Images</h2><div class="cards">{''.join(cards) or '<p>No supported images found.</p>'}</div></body></html>"""
    path.write_text(document, encoding="utf-8")
