"""Generate a polished 1-page PDF project overview for SmartPack AI."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_PDF = PROJECT_ROOT / "SmartPack_AI_Project_Overview.pdf"

DARK_GREEN = colors.HexColor("#0D3B26")
PRIMARY_GREEN = colors.HexColor("#146C43")
SOFT_GREEN = colors.HexColor("#E8F5EE")
BORDER_GRAY = colors.HexColor("#CFE0D6")
INK = colors.HexColor("#16241C")
MUTED = colors.HexColor("#4B5E53")
ROW_ALT = colors.HexColor("#F7FBF8")


def build_pdf(out_path: Path = OUT_PDF) -> Path:
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=13 * mm,
        rightMargin=13 * mm,
        topMargin=11 * mm,
        bottomMargin=10 * mm,
        title="SmartPack AI - Project Overview & Abstract",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "BannerTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=15.5,
        leading=18.5,
        textColor=colors.white,
    )
    sub_style = ParagraphStyle(
        "BannerSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.8,
        leading=11.5,
        textColor=colors.HexColor("#DCF2E6"),
    )
    sec_style = ParagraphStyle(
        "SectionHead",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=10.8,
        leading=13,
        textColor=DARK_GREEN,
        spaceBefore=5,
        spaceAfter=3,
    )
    bullet_style = ParagraphStyle(
        "BulletPoint",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11.4,
        textColor=INK,
        leftIndent=10,
        firstLineIndent=-10,
        spaceAfter=3.2,
    )
    cell_hdr = ParagraphStyle(
        "CellHdr",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.2,
        leading=10.5,
        textColor=colors.white,
    )
    cell_body = ParagraphStyle(
        "CellBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.0,
        leading=10.3,
        textColor=INK,
    )
    cell_bold = ParagraphStyle(
        "CellBold",
        parent=cell_body,
        fontName="Helvetica-Bold",
        textColor=DARK_GREEN,
    )
    kpi_num = ParagraphStyle(
        "KpiNum",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=13,
        textColor=PRIMARY_GREEN,
        alignment=1,
    )
    kpi_lbl = ParagraphStyle(
        "KpiLbl",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.4,
        leading=9.5,
        textColor=MUTED,
        alignment=1,
    )
    foot_style = ParagraphStyle(
        "Footer",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.6,
        leading=10,
        textColor=MUTED,
    )

    usable_w = A4[0] - 26 * mm

    # 1. Header Banner
    banner = Table(
        [[
            Paragraph(
                "SmartPack AI: Intelligent Food Packaging Material Recommendation System",
                title_style,
            )
        ], [
            Paragraph(
                "Hybrid Packaging-Science & Machine Learning Decision-Support Platform for Food Commodities",
                sub_style,
            )
        ]],
        colWidths=[usable_w],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), DARK_GREEN),
        ("TOPPADDING", (0, 0), (0, 0), 8),
        ("BOTTOMPADDING", (0, 0), (0, 0), 2),
        ("TOPPADDING", (0, 1), (0, 1), 1),
        ("BOTTOMPADDING", (0, 1), (0, 1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
    ]))

    # 2. KPI Strip
    kpis = [
        ("975", "Food Commodities\n(Swiss FCD + Benchmarks)"),
        ("42", "Packaging Materials\n(35 Git + 7 Reference)"),
        ("197", "Unit-Cleaned Lab\nPermeability Records"),
        ("98.58%", "Random Forest 5-Fold\nGroup CV Accuracy"),
    ]
    kpi_table = Table(
        [[[Paragraph(num, kpi_num), Paragraph(lbl.replace("\n", "<br/>"), kpi_lbl)] for num, lbl in kpis]],
        colWidths=[usable_w / 4.0] * 4,
    )
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SOFT_GREEN),
        ("BOX", (0, 0), (-1, -1), 0.75, BORDER_GRAY),
        ("INNERGRID", (0, 0), (-1, -1), 0.75, BORDER_GRAY),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))

    # 3. Main Abstract (6 Points)
    abstract_points = [
        ("1. Problem & Need:", "Improper food packaging causes moisture gain, lipid oxidation, microbial spoilage, and postharvest losses. Small food manufacturers, farmers, and startups often lack technical expertise to match barrier properties (OTR, WVTR) and storage needs to suitable films."),
        ("2. Multi-Source Open Datasets:", "Integrates 197 unit-cleaned permeability observations and 8 food barrier categories from Wageningen/CIRAD's <i>Food-Pack-Mapper</i> with 975 food commodities (966 lab-measured foods from the Swiss Food Composition Database plus 9 curated benchmarks) enriched with FDA pH and UC Davis respiration rates."),
        ("3. Hybrid AI & Scientific Engine:", "Combines deterministic food-packaging safety gates (operating temperature bounds, high-OTR respiration safety for fresh produce, grease resistance, and moisture sensitivity) with a pure-NumPy Random Forest classifier trained on 7,182 food-material pairs (98.58% CV accuracy, 0.9580 macro F1)."),
        ("4. Complete Technical Outputs:", "Computes target OTR/WVTR ranges, film thickness, sealability, mechanical strength, Modified Atmosphere Packaging (MAP) gas mixes, Q10-adjusted shelf-life estimates vs. unpackaged baselines, cost tiers, and commodity-specific packaging benefits."),
        ("5. Sustainability & Trade-Off Optimization:", "Evaluates compostable bio-polymers and recyclable mono-materials alongside conventional laminates across four modes (Balanced, Eco-First, Performance, Cost-Optimized), with end-of-life guidance and side-by-side comparison."),
        ("6. Interactive Studio & Active Learning:", "Delivers a strict manual-submit web workspace with an interactive log-log OTR vs. WVTR safe-zone plot, printable/JSON spec sheets, batch traceability cards, and an experimental lab feedback loop for continuous retraining."),
    ]

    # 4. Uniqueness Comparison Table
    comp_rows = [[
        Paragraph("Dimension", cell_hdr),
        Paragraph("Existing Tools / Manual Selection", cell_hdr),
        Paragraph("SmartPack AI (Unique Advantage)", cell_hdr),
    ]]
    comparisons = [
        (
            "Data Coverage & Cleaning",
            "Static PDF datasheets or raw literature tables (e.g., Food-Pack-Mapper has 8 broad food boxes and text-mined unit outliers).",
            "Resolves unit-conversion anomalies (per-second & extreme outliers) across 197 git observations and connects 42 materials to 975 searchable real foods.",
        ),
        (
            "Safety & Accuracy",
            "Purely manual guesswork or black-box ML that can recommend unsafe films (e.g., low-OTR film on respiring produce).",
            "Enforces hard packaging-science safety gates (anaerobic respiration, temperature limits, grease/humidity failures) before Random Forest ranking.",
        ),
        (
            "Decision Scope",
            "Focuses only on raw OTR/WVTR numbers without shelf life, MAP gas ratios, cost, or disposal impact.",
            "Outputs barrier targets, MAP gas composition, shelf-life extension %, cost tier, eco score (0-100), and side-by-side material comparison.",
        ),
        (
            "Workflow & Learning",
            "One-way static lookup with no mechanism to capture pilot packaging test outcomes.",
            "Strict full-entry validation prevents premature results; built-in Active Learning flags uncertain cases and retrains from lab feedback logs.",
        ),
        (
            "Deployment & Portability",
            "Heavy cloud/GPU stacks or fragmented notebooks unsuitable for local SME deployment.",
            "Self-contained FastAPI + pure-NumPy ML + zero-CDN SVG web UI runs locally offline on standard Python with automated test coverage.",
        ),
    ]
    for dim, old_v, new_v in comparisons:
        comp_rows.append([
            Paragraph(dim, cell_bold),
            Paragraph(old_v, cell_body),
            Paragraph(new_v, cell_body),
        ])

    comp_table = Table(
        comp_rows,
        colWidths=[usable_w * 0.19, usable_w * 0.37, usable_w * 0.44],
    )
    comp_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_GREEN),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT]),
        ("BOX", (0, 0), (-1, -1), 0.75, BORDER_GRAY),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))

    # 5. Architecture & Tech Stack Box
    arch_table = Table(
        [[
            Paragraph("<b>Data Pipeline:</b> Python CSV extraction &amp; normalization from Food-Pack-Mapper (git) + Swiss FCD (food-composition-ch).", foot_style),
            Paragraph("<b>AI &amp; Science Engine:</b> Pure-NumPy Random Forest + Decision Tree (5-fold group CV) + deterministic barrier &amp; Q10 shelf-life rules.", foot_style),
            Paragraph("<b>Web App &amp; Verification:</b> FastAPI + responsive HTML/SVG UI (strict 12-field validation, permeability map, feedback API) + 6/6 unit tests.", foot_style),
        ]],
        colWidths=[usable_w / 3.0] * 3,
    )
    arch_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), ROW_ALT),
        ("BOX", (0, 0), (-1, -1), 0.75, BORDER_GRAY),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]))

    story = [
        banner,
        Spacer(1, 5),
        kpi_table,
        Paragraph("Main Abstract (6 Key Points)", sec_style),
    ]
    for lead, text in abstract_points:
        story.append(Paragraph(f"&bull; <b>{lead}</b> {text}", bullet_style))

    story.extend([
        Paragraph("What Makes SmartPack AI Unique Compared to Existing Systems", sec_style),
        comp_table,
        Spacer(1, 5),
        Paragraph("Implementation &amp; Verification Summary", sec_style),
        arch_table,
    ])

    doc.build(story)
    return out_path


if __name__ == "__main__":
    out = build_pdf()
    print(f"Generated PDF: {out} ({out.stat().st_size} bytes)")
