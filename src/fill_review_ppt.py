"""Populate the BVRIT Mini Project Zeroth Review PPTX template in simple, panel-friendly language."""

from __future__ import annotations

import copy
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

TEMPLATE_PATH = Path(r"C:\Users\Etikala Adithya\Downloads\0th review ppt template.pptx")
SCRATCH_OUT = Path(r"C:\Users\Etikala Adithya\.gemini\antigravity\scratch\food-packaging-recommender\Mini_Project_Zeroth_Review_Completed.pptx")
DESKTOP_OUT = Path(r"C:\Users\Etikala Adithya\OneDrive\Desktop\food packaging recomendation system\Mini_Project_Zeroth_Review_Completed.pptx")

NAVY = RGBColor(0, 32, 96)
DARK_INK = RGBColor(25, 35, 45)
TEAL = RGBColor(20, 108, 67)
HEADER_BG = RGBColor(0, 32, 96)
ROW_ALT = RGBColor(242, 246, 252)
WHITE = RGBColor(255, 255, 255)
DATE_STR = "Date: December 15, 2026"

LITERATURE_PAPERS = [
    [
        "2006",
        "Kjellgren et al.",
        "Barrier and surface properties of chitosan-coated greaseproof paper",
        "Carbohydrate Polymers",
        "Lab film coating & gas testing",
        "Natural chitosan blocks oil & oxygen",
        "Greaseproof paper coated with chitosan",
        "Eco-friendly grease & air protection",
        "Test on real oily & baked foods",
    ],
    [
        "2012",
        "Kurek et al.",
        "Barrier properties of chitosan coated polyethylene",
        "Journal of Membrane Science",
        "Experimental permeability study",
        "Combining two layers improves barrier",
        "PE film coated with thin chitosan layer",
        "Cuts oxygen leakage in normal plastic",
        "Check performance in humid storage",
    ],
    [
        "2013",
        "Peelman et al.",
        "Application of bioplastics for food packaging",
        "Trends in Food Science & Tech.",
        "Literature & industry review",
        "Bioplastics vs normal plastics",
        "Matching bio-films to food groups",
        "Shows limits of PLA & starch films",
        "Improve moisture blocking in bio-films",
    ],
    [
        "2013",
        "Guillaume et al.",
        "Gas transfer of wheat gluten coated paper for fresh parsley",
        "Journal of Food Engineering",
        "Fresh vegetable storage experiment",
        "Produce keeps breathing after harvest",
        "Paper coated with plant protein for MAP",
        "Lets fresh herbs breathe safely",
        "Extend to other leafy vegetables",
    ],
    [
        "2016",
        "Mistriotis et al.",
        "Biodegradable EMAP for fruits & vegetables using micro-perforated PLA",
        "Postharvest Biology & Tech.",
        "Tiny-hole film & produce trial",
        "Laser holes balance O2 and CO2",
        "Micro-perforated eco-friendly PLA bag",
        "Stops fruit rotting in sealed packs",
        "Build software to pick hole size",
    ],
    [
        "2016",
        "Guillard et al.",
        "Predictive model coupling gas transfer and microbial growth in MAP",
        "Food Microbiology",
        "Math model + lab food testing",
        "Gas flow affects bacteria growth",
        "Joint gas & spoilage prediction model",
        "Predicts safe shelf life accurately",
        "Turn models into easy user tools",
    ],
    [
        "2018",
        "Wang et al.",
        "Moisture and oxygen barrier properties of cellulose nanomaterial films",
        "ACS Sustainable Chem. & Eng.",
        "Comparative material review",
        "Plant cellulose slows down gases",
        "Cellulose nanomaterial barrier films",
        "Strong green option for dry foods",
        "Lower cost for small food makers",
    ],
    [
        "2021",
        "Lentschat et al.",
        "Food packaging permeability and composition dataset for text-mining",
        "Data in Brief",
        "Open research dataset building",
        "Collecting lab film values from papers",
        "TRANSMAT open packaging database",
        "Gives standard OTR & WVTR data",
        "Clean units and link to real foods",
    ],
    [
        "2023",
        "Ahmed et al.",
        "Impact of MAP on dates quality using Artificial Neural Networks",
        "Foods",
        "Storage test + AI prediction",
        "Gas mix & temp control fruit quality",
        "Neural network predicts fruit quality",
        "AI accurately predicts shelf life",
        "Support many food items at once",
    ],
    [
        "2026",
        "Yeh & Turan",
        "Mapping gas permeability of sustainable packaging by clustering",
        "npj Science of Food",
        "Unsupervised ML clustering",
        "Group films by OTR & WVTR needs",
        "Food-Pack-Mapper visual selector",
        "Matches 8 food groups to green films",
        "Add shelf life, fat, pH & AI helper",
    ],
]

REFERENCES_CHRONO = [
    ("Kjellgren, H., Gallstedt, M., Engstrom, G., & Jarnstrom, L.", "Barrier and surface properties of chitosan-coated greaseproof paper", "Carbohydrate Polymers", "vol. 65, no. 4, pp. 453-460, 2006."),
    ("Kurek, M., Scetar, M., Voilley, A., Galic, K., & Debeaufort, F.", "Barrier properties of chitosan coated polyethylene", "Journal of Membrane Science", "vol. 403-404, pp. 162-168, 2012."),
    ("Peelman, N., Ragaert, P., De Meulenaer, B., et al.", "Application of bioplastics for food packaging", "Trends in Food Science & Technology", "vol. 32, no. 2, pp. 128-141, 2013."),
    ("Guillaume, C., Guehi, D., Gontard, N., & Gastaldi, E.", "Gas transfer properties of wheat gluten coated paper adapted to eMAP of fresh parsley", "Journal of Food Engineering", "vol. 119, no. 2, pp. 362-369, 2013."),
    ("Mistriotis, A., Briassoulis, D., Giannoulis, A., & D'Aquino, S.", "Design of biodegradable bio-based equilibrium modified atmosphere packaging (EMAP) for fresh fruits and vegetables by using micro-perforated poly-lactic acid (PLA) films", "Postharvest Biology and Technology", "vol. 111, pp. 380-389, 2016."),
    ("Guillard, V., Couvert, O., Stahl, V., et al.", "Validation of a predictive model coupling gas transfer and microbial growth in fresh food packed under modified atmosphere", "Food Microbiology", "vol. 58, pp. 43-55, 2016."),
    ("Wang, J., Gardner, D. J., Stark, N. M., et al.", "Moisture and oxygen barrier properties of cellulose nanomaterial-based films", "ACS Sustainable Chemistry & Engineering", "vol. 6, no. 1, pp. 49-70, 2018."),
    ("Lentschat, M., Buche, P., Dibie-Barthelemy, J., Roche, M., et al.", "Food packaging permeability and composition dataset dedicated to text-mining", "Data in Brief", "vol. 36, art. 107135, 2021."),
    ("Ahmed, A. R., Aleid, S. M., & Mohammed, M.", "Impact of modified atmosphere packaging conditions on quality of dates: Experimental study and predictive analysis using artificial neural networks", "Foods", "vol. 12, 2023."),
    ("Yeh, T.-Y., & Turan, D.", "Mapping gas permeability of sustainable packaging materials to link food barrier needs by clustering algorithms", "npj Science of Food", "vol. 10, no. 1, art. 96, 2026."),
]


def _set_footer(slide, page_num: int) -> None:
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        t = sh.text_frame.text.strip()
        if t.startswith("Date:") or "April 11, 2023" in t:
            sh.text_frame.paragraphs[0].text = DATE_STR
            for r in sh.text_frame.paragraphs[0].runs:
                r.font.name = "Cambria"
                r.font.size = Pt(14)
                r.font.bold = True
                r.font.color.rgb = NAVY
        elif t.isdigit():
            sh.text_frame.paragraphs[0].text = str(page_num)
            for r in sh.text_frame.paragraphs[0].runs:
                r.font.name = "Cambria"
                r.font.size = Pt(14)
                r.font.bold = True
                r.font.color.rgb = NAVY


def _add_bullet_panel(slide, items: list[tuple[str, str]], top_in: float = 1.45, font_pt: float = 18.0) -> None:
    box = slide.shapes.add_textbox(Inches(0.65), Inches(top_in), Inches(12.0), Inches(5.2))
    tf = box.text_frame
    tf.word_wrap = True
    tf.clear()
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_before = Pt(4)
        p.space_after = Pt(10)
        p.line_spacing = 1.2

        r_bullet = p.add_run()
        r_bullet.text = "\u2022  "
        r_bullet.font.name = "Cambria"
        r_bullet.font.size = Pt(font_pt)
        r_bullet.font.bold = True
        r_bullet.font.color.rgb = TEAL

        r_lead = p.add_run()
        r_lead.text = lead + " "
        r_lead.font.name = "Cambria"
        r_lead.font.size = Pt(font_pt)
        r_lead.font.bold = True
        r_lead.font.color.rgb = NAVY

        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = "Cambria"
        r_body.font.size = Pt(font_pt)
        r_body.font.color.rgb = DARK_INK


def _fill_lit_table(table, rows_data: list[list[str]]) -> None:
    """Fill the template's plain black-and-white block table without extra colors or styles."""
    # Ensure header row uses clean black text on the template's white/bordered cells
    for cell in table.rows[0].cells:
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        for p in cell.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(11)
                r.font.bold = True
                r.font.color.rgb = RGBColor(0, 0, 0)

    # Clear all 6 data rows first, then populate rows_data in plain black text
    for r_idx in range(1, len(table.rows)):
        row = table.rows[r_idx]
        for c_idx in range(len(table.columns)):
            cell = row.cells[c_idx]
            cell.vertical_anchor = MSO_ANCHOR.TOP
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = rows_data[r_idx - 1][c_idx] if (r_idx - 1) < len(rows_data) else ""
            p.alignment = PP_ALIGN.LEFT
            for r in p.runs:
                r.font.name = "Calibri"
                r.font.size = Pt(9.5)
                r.font.bold = False
                r.font.color.rgb = RGBColor(0, 0, 0)


def _duplicate_slide_after(prs: Presentation, src_index: int, insert_index: int):
    src_slide = prs.slides[src_index]
    new_slide = prs.slides.add_slide(src_slide.slide_layout)
    for sh in list(new_slide.shapes):
        sp = sh._element
        sp.getparent().remove(sp)
    for sh in src_slide.shapes:
        new_el = copy.deepcopy(sh._element)
        new_slide.shapes._spTree.insert_element_before(new_el, "p:extLst")

    # Move newly added slide ID to insert_index
    sldIdLst = prs.slides._sldIdLst
    sld_ids = list(sldIdLst)
    last_id = sld_ids[-1]
    sldIdLst.remove(last_id)
    sldIdLst.insert(insert_index, last_id)
    return new_slide


def build_ppt() -> None:
    prs = Presentation(str(TEMPLATE_PATH))

    # Duplicate Slide 3 (index 2) to index 3 so 10 papers fit cleanly as 5 + 5
    _duplicate_slide_after(prs, src_index=2, insert_index=3)

    # --- SLIDE 1: Title ---
    s1 = prs.slides[0]
    s1.shapes[2].top = Inches(3.45)
    s1.shapes[2].height = Inches(1.1)
    tf_title = s1.shapes[2].text_frame
    tf_title.word_wrap = True
    p = tf_title.paragraphs[0]
    p.text = ""
    r1 = p.add_run()
    r1.text = "Title : "
    r1.font.name = "Bookman Old Style"
    r1.font.size = Pt(18)
    r1.font.bold = True
    r1.font.color.rgb = NAVY
    r2 = p.add_run()
    r2.text = "AI-Based Intelligent Food Packaging Material Recommendation System for Food Commodities"
    r2.font.name = "Bookman Old Style"
    r2.font.size = Pt(18)
    r2.font.bold = True
    r2.font.color.rgb = TEAL

    # By:
    tf_by = s1.shapes[3].text_frame
    tf_by.word_wrap = True
    tf_by.clear()
    p0 = tf_by.paragraphs[0]
    rb = p0.add_run()
    rb.text = "By:"
    rb.font.name = "Bookman Old Style"
    rb.font.size = Pt(16)
    rb.font.bold = True
    rb.font.color.rgb = NAVY
    p1 = tf_by.add_paragraph()
    rs = p1.add_run()
    rs.text = "Etikala Adithya (Reg No: [Enter Roll No])"
    rs.font.name = "Bookman Old Style"
    rs.font.size = Pt(15)
    rs.font.color.rgb = DARK_INK

    # Guided By:
    tf_g = s1.shapes[4].text_frame
    tf_g.word_wrap = True
    tf_g.clear()
    pg0 = tf_g.paragraphs[0]
    rg = pg0.add_run()
    rg.text = "Guided By:"
    rg.font.name = "Bookman Old Style"
    rg.font.size = Pt(16)
    rg.font.bold = True
    rg.font.color.rgb = NAVY
    pg1 = tf_g.add_paragraph()
    rg1 = pg1.add_run()
    rg1.text = "[Guide Name, Qualification]\n[Designation, Dept. of CSE]"
    rg1.font.name = "Bookman Old Style"
    rg1.font.size = Pt(14.5)
    rg1.font.color.rgb = DARK_INK

    # --- SLIDE 2: Outline ---
    _set_footer(prs.slides[1], 2)

    # --- SLIDE 3 & 4: Literature Survey (6 + 4 = 10 papers in plain block table) ---
    s3 = prs.slides[2]
    _fill_lit_table(s3.shapes[4].table, LITERATURE_PAPERS[:6])
    _set_footer(s3, 3)

    s4 = prs.slides[3]
    s4.shapes[0].text_frame.paragraphs[0].text = "Literature Survey (Continued)"
    for r in s4.shapes[0].text_frame.paragraphs[0].runs:
        r.font.name = "Cambria"
        r.font.size = Pt(32)
        r.font.bold = True
        r.font.color.rgb = NAVY
    _fill_lit_table(s4.shapes[4].table, LITERATURE_PAPERS[6:])
    _set_footer(s4, 4)

    # --- SLIDE 5: Existing System (Min 3 / Max 5 points) ---
    s5 = prs.slides[4]
    s5.shapes[0].text_frame.paragraphs[0].text = "Existing System"
    for r in s5.shapes[0].text_frame.paragraphs[0].runs:
        r.font.name = "Cambria"
        r.font.size = Pt(32)
        r.font.bold = True
        r.font.color.rgb = NAVY
    _add_bullet_panel(
        s5,
        [
            ("Manual Guesswork:", "Small food makers, farmers, and startups still choose packaging by trial-and-error or costly expert help."),
            ("Fixed Plastic Charts Only:", "Existing tables give general film numbers without checking the food's moisture, oil, acidity (pH), or storage weather."),
            ("Ignores Breathing Fresh Foods:", "Most simple tools do not check how fresh fruits and vegetables breathe, which causes early rotting in sealed bags."),
            ("No All-in-One Comparison:", "Current tools do not show shelf life, eco-friendly options, cost, and material photos together in one easy screen."),
        ],
        top_in=1.55,
        font_pt=19.0,
    )
    _set_footer(s5, 5)

    # --- SLIDE 6: Problem Statement (Min 2 / Max 3 points) ---
    s6 = prs.slides[5]
    s6.shapes[0].text_frame.paragraphs[0].text = "Problem Statement"
    for r in s6.shapes[0].text_frame.paragraphs[0].runs:
        r.font.name = "Cambria"
        r.font.size = Pt(32)
        r.font.bold = True
        r.font.color.rgb = NAVY
    _add_bullet_panel(
        s6,
        [
            ("Food Spoilage from Wrong Packs:", "Using the wrong plastic lets air or water pass through, making snacks soggy, oils stale, and fresh produce rot fast."),
            ("Lack of Technical Knowledge:", "Farmers and small food units need an easy way to know the right film thickness, gas protection, and sealing style."),
            ("Need for a Smart Eco-Friendly Tool:", "We need an AI system that reads food details and storage weather to suggest safe, affordable, and green packaging."),
        ],
        top_in=1.65,
        font_pt=20.0,
    )
    _set_footer(s6, 6)

    # --- SLIDE 7: Objectives (Min 2 / Max 3 points) ---
    s7 = prs.slides[6]
    s7.shapes[0].text_frame.paragraphs[0].text = "Objectives"
    for r in s7.shapes[0].text_frame.paragraphs[0].runs:
        r.font.name = "Cambria"
        r.font.size = Pt(32)
        r.font.bold = True
        r.font.color.rgb = NAVY
    _add_bullet_panel(
        s7,
        [
            ("Build a Clean Food & Film Database:", "Combine real lab film permeability data with real food properties (moisture, fat, pH, and breathing rate)."),
            ("Give Safe & Accurate AI Suggestions:", "Use food-safety rules and Machine Learning (Random Forest + Gemini AI) to pick the best films, thickness, gas mix, and shelf life."),
            ("Make It Easy & Eco-Friendly:", "Show material photos, simple benefits, and green compostable or recyclable options anyone can understand."),
        ],
        top_in=1.65,
        font_pt=20.0,
    )
    _set_footer(s7, 7)

    # --- SLIDE 8: Tentative Proposed Model (Min 5 / Max 7 points) ---
    s8 = prs.slides[7]
    s8.shapes[0].text_frame.paragraphs[0].text = "Tentative Proposed Model"
    for r in s8.shapes[0].text_frame.paragraphs[0].runs:
        r.font.name = "Cambria"
        r.font.size = Pt(32)
        r.font.bold = True
        r.font.color.rgb = NAVY
    _add_bullet_panel(
        s8,
        [
            ("1. Easy Input + AI Quick Fill:", "Users pick from 975+ foods, type food details, or write one simple sentence for Gemini AI to fill the form."),
            ("2. Safety Rules Check First:", "The system checks temperature, oil resistance, and breathing needs so unsafe films are blocked right away."),
            ("3. Random Forest ML Ranking:", "A trained Machine Learning model scores 42 packaging materials and ranks the top matches accurately."),
            ("4. Clear Visual Output & Benefits:", "Shows a real photo of the top material, needed air/water limits, thickness, expected shelf life, cost, and eco score."),
            ("5. Safe-Zone Map & Compare:", "Plots all materials on an easy chart and lets users compare up to 3 films side by side."),
            ("6. AI Q&A & Lab Feedback:", "Includes a multilingual Gemini AI helper and saves real storage test results to improve future predictions."),
        ],
        top_in=1.35,
        font_pt=17.0,
    )
    _set_footer(s8, 8)

    # --- SLIDE 9: Abstract ---
    s9 = prs.slides[8]
    _add_bullet_panel(
        s9,
        [
            ("What It Solves:", "Good packaging keeps food fresh and safe, yet small producers and farmers struggle to pick the right film."),
            ("How It Works:", "SmartPack AI takes simple food inputs (moisture, fat, pH, breathing rate) and storage conditions (temp, humidity, days)."),
            ("Real Data + AI Engine:", "Uses 197 cleaned lab records, 42 materials, and 975 foods with safety rules, Random Forest ML (98.58% accuracy), and Gemini AI."),
            ("Helpful Output:", "Gives the best film with photos, thickness, gas mix (MAP), shelf-life estimate, green alternatives, and clear benefits."),
        ],
        top_in=1.55,
        font_pt=19.0,
    )
    _set_footer(s9, 9)

    # --- SLIDE 10: References (Min 10 in chronological order) ---
    s10 = prs.slides[9]
    s10.shapes[0].text_frame.paragraphs[0].text = "References (Chronological Order)"
    for r in s10.shapes[0].text_frame.paragraphs[0].runs:
        r.font.name = "Cambria"
        r.font.size = Pt(30)
        r.font.bold = True
        r.font.color.rgb = NAVY

    ref_box = s10.shapes[4]
    ref_box.left = Inches(0.55)
    ref_box.top = Inches(1.25)
    ref_box.width = Inches(12.2)
    ref_box.height = Inches(5.45)
    tf_ref = ref_box.text_frame
    tf_ref.word_wrap = True
    tf_ref.clear()
    for idx, (authors, title, journal, rest) in enumerate(REFERENCES_CHRONO, start=1):
        p = tf_ref.paragraphs[0] if idx == 1 else tf_ref.add_paragraph()
        p.space_before = Pt(2)
        p.space_after = Pt(5)
        p.line_spacing = 1.12

        r1 = p.add_run()
        r1.text = f"[{idx}] {authors} \"{title},\" "
        r1.font.name = "Bookman Old Style"
        r1.font.size = Pt(11.5)
        r1.font.color.rgb = DARK_INK

        r2 = p.add_run()
        r2.text = journal
        r2.font.name = "Bookman Old Style"
        r2.font.size = Pt(11.5)
        r2.font.italic = True
        r2.font.color.rgb = NAVY

        r3 = p.add_run()
        r3.text = f", {rest}"
        r3.font.name = "Bookman Old Style"
        r3.font.size = Pt(11.5)
        r3.font.color.rgb = DARK_INK
    _set_footer(s10, 10)

    # --- SLIDE 11: Thank You ---
    _set_footer(prs.slides[10], 11)

    SCRATCH_OUT.parent.mkdir(parents=True, exist_ok=True)
    DESKTOP_OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(SCRATCH_OUT))
    prs.save(str(DESKTOP_OUT))
    print(f"Saved {len(prs.slides)} slides to:\n  {SCRATCH_OUT}\n  {DESKTOP_OUT}")


if __name__ == "__main__":
    build_ppt()
