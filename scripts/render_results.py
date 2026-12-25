"""Draw the README figure from the checked-in numerical reference (stdlib only)."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "docs/hedge-gains.svg"


def render():
    data = json.loads((ROOT / "reference/expected.json").read_text(encoding="utf-8"))
    ink, grey = "#132d44", "#435e71"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 366" width="980" height="366" role="img" aria-labelledby="title desc">',
        '<title id="title">One-session hedge RMSE reduction on TAIFEX</title>',
        '<desc id="desc">Points show gains over Black-76 and the adapted Hull–White hedge. Bars give 95% bootstrap intervals. Both tests pass for the historical period. The recent period is exploratory.</desc>',
        '<rect width="980" height="366" fill="#f6f9fc" rx="12"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif">',
    ]

    def label(x, y, value, size=15, color=ink, weight=400, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{value}</text>'
        )

    def x(value):
        return round(303 + value * 34, 2)

    label(24, 37, "Reduction in one-session hedge RMSE", 23, weight=700)
    label(
        24,
        63,
        "Liquid TXO pairs  /  Before costs  /  Positive values favor the adaptive hedge",
        15,
        grey,
    )
    label(24, 100, "PERIOD", 12, grey, 700)
    label(162, 100, "BENCHMARK", 12, grey, 700)
    label(807, 100, "GAIN", 12, grey, 700, "end")
    label(948, 100, "HOLM p", 12, grey, 700, "end")
    for tick in range(0, 13, 3):
        u = x(tick)
        color = "#859aaa" if tick == 0 else "#d4e0ea"
        parts.append(f'<path d="M{u} 110V300" stroke="{color}" stroke-width="1.5"/>')
        label(u, 100, f"{tick}%", 13, grey, anchor="middle")
    parts.append('<path d="M24 110H952 M24 205H952 M24 300H952" stroke="#d4e0ea"/>')
    for n, (panel, period, caption, color) in enumerate(
        [
            ("historical", "2008–2017", "Transfer test", "#006e66"),
            ("recent", "2024–Nov 2026", "Exploratory", "#355cb3"),
        ]
    ):
        y = 139 + n * 95
        label(24, y + 8, period, 14, weight=700)
        label(24, y + 32, caption, 14, grey)
        for j, row in enumerate(data[panel]["primary"]):
            v = y + j * 38
            label(
                162, v + 5, {"black": "Black-76", "hw": "Hull–White"}[row["reference"]]
            )
            a, b, estimate = (x(row[k]) for k in ("low_pct", "high_pct", "gain_pct"))
            parts.extend(
                [
                    f'<path d="M{a} {v}H{b} M{a} {v - 6}v12 M{b} {v - 6}v12" stroke="{color}" stroke-width="3"/>',
                    f'<circle cx="{estimate}" cy="{v}" r="7.5" fill="{color}" stroke="#fff" stroke-width="2"/>',
                ]
            )
            label(807, v + 5, f"{row['gain_pct']:.2f}%", 16, color, 700, "end")
            label(948, v + 5, f"{row['p_holm']:.4f}", 16, ink, 400, "end")
    label(
        24,
        326,
        "Bars show 95% paired block-bootstrap intervals. The p-values use one-sided HAC tests.",
        15,
        grey,
    )
    label(
        24,
        348,
        "December 2026 has only 15 dates and is reported separately without inference.",
        15,
        grey,
    )
    return ("\n".join(parts + ["</g>", "</svg>"]) + "\n").encode("utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    data = render()
    if cli.parse_args().check:
        if TARGET.read_bytes() != data:
            raise SystemExit(
                "Regenerate the chart with python scripts/render_results.py"
            )
    else:
        TARGET.write_bytes(data)
    print("PASS", TARGET.name)
