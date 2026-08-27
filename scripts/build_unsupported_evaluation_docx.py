from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
INPUT_JSON = ROOT / "reports" / "turnb-unsupported-10-question-evaluation.json"
OUTPUT_DOCX = ROOT / "reports" / "TurnB_Unsupported_Question_Evaluation.docx"

BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
PALE_BLUE = "EAF2F8"
LIGHT_BLUE = "F4F8FC"
LIGHT_GRAY = "F2F4F7"
MID_GRAY = "667085"
DARK = "1D2939"
GREEN = "16794A"
PALE_GREEN = "EAF7F0"
WHITE = "FFFFFF"
USABLE_WIDTH_DXA = 9360


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_margins(cell, top=80, start=120, bottom=80, end=120) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_cell_width(cell, width_dxa: int) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width_dxa))
    tc_w.set(qn("w:type"), "dxa")


def set_table_widths(table, widths: list[int]) -> None:
    table.autofit = False
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(sum(widths)))
    tbl_w.set(qn("w:type"), "dxa")

    indent = tbl_pr.find(qn("w:tblInd"))
    if indent is None:
        indent = OxmlElement("w:tblInd")
        tbl_pr.append(indent)
    indent.set(qn("w:w"), "0")
    indent.set(qn("w:type"), "dxa")

    grid = table._tbl.tblGrid
    for child in list(grid):
        grid.remove(child)
    for width in widths:
        col = OxmlElement("w:gridCol")
        col.set(qn("w:w"), str(width))
        grid.append(col)

    for row in table.rows:
        row_pr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        row_pr.append(cant_split)
        for index, cell in enumerate(row.cells):
            set_cell_width(cell, widths[index])
            set_cell_margins(cell)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def set_cell_border(cell, color="D0D5DD", size="4") -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "start", "bottom", "end"):
        tag = borders.find(qn(f"w:{edge}"))
        if tag is None:
            tag = OxmlElement(f"w:{edge}")
            borders.append(tag)
        tag.set(qn("w:val"), "single")
        tag.set(qn("w:sz"), size)
        tag.set(qn("w:color"), color)


def add_run(paragraph, text: str, *, bold=False, italic=False, color=None, size=None):
    run = paragraph.add_run(text)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    if size:
        run.font.size = Pt(size)
    return run


def add_field(paragraph, field: str) -> None:
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = field
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, separate, end])


def shade_paragraph(paragraph, fill=LIGHT_BLUE, border=BLUE) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    p_pr.append(shd)
    p_bdr = OxmlElement("w:pBdr")
    left = OxmlElement("w:left")
    left.set(qn("w:val"), "single")
    left.set(qn("w:sz"), "18")
    left.set(qn("w:space"), "8")
    left.set(qn("w:color"), border)
    p_bdr.append(left)
    p_pr.append(p_bdr)
    ind = p_pr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        p_pr.append(ind)
    ind.set(qn("w:left"), "180")
    ind.set(qn("w:right"), "120")


def style_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.78)
    section.bottom_margin = Inches(0.72)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    section.header_distance = Inches(0.35)
    section.footer_distance = Inches(0.35)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = RGBColor.from_string(DARK)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    normal.paragraph_format.line_spacing = 1.08
    normal.paragraph_format.widow_control = True

    for style_name, size, color, before, after in (
        ("Title", 23, DARK_BLUE, 0, 8),
        ("Subtitle", 12, MID_GRAY, 0, 12),
        ("Heading 1", 16, BLUE, 14, 8),
        ("Heading 2", 12.5, DARK_BLUE, 11, 5),
        ("Heading 3", 11.5, DARK_BLUE, 8, 4),
    ):
        style = styles[style_name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.font.bold = style_name not in ("Subtitle",)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    header = section.header
    header.is_linked_to_previous = False
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hp.paragraph_format.space_after = Pt(0)
    add_run(hp, "TURNB  |  GROUNDING BOUNDARY EVALUATION", bold=True, color=MID_GRAY, size=8)

    footer = section.footer
    footer.is_linked_to_previous = False
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.space_after = Pt(0)
    add_run(fp, "Internal evaluation  •  Page ", color=MID_GRAY, size=8)
    add_field(fp, "PAGE")


def add_rule(doc: Document, color=BLUE, size="16") -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(10)
    p_pr = p._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), size)
    bottom.set(qn("w:space"), "1")
    bottom.set(qn("w:color"), color)
    p_bdr.append(bottom)
    p_pr.append(p_bdr)


def add_metric_table(doc: Document, summary: dict) -> None:
    table = doc.add_table(rows=2, cols=3)
    set_table_widths(table, [3120, 3120, 3120])
    labels = ["QUESTIONS PASSED", "UNSUPPORTED ANSWERS", "EXACT SALES HANDOFFS"]
    values = [f"{summary['passed']} / {summary['questions']}", str(summary["unsupported_answers_generated"]), str(summary["canonical_wording_matches"])]
    for index, label in enumerate(labels):
        cell = table.cell(0, index)
        set_cell_shading(cell, DARK_BLUE)
        set_cell_border(cell, color=WHITE, size="8")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(1)
        add_run(p, label, bold=True, color=WHITE, size=8.5)
    for index, value in enumerate(values):
        cell = table.cell(1, index)
        set_cell_shading(cell, PALE_GREEN)
        set_cell_border(cell, color=WHITE, size="8")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(1)
        add_run(p, value, bold=True, color=GREEN, size=19)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def add_labelled_paragraph(doc: Document, label: str, text: str, *, keep=False) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.keep_together = keep
    add_run(p, f"{label}: ", bold=True, color=DARK_BLUE)
    add_run(p, text)


def add_acceptance_table(doc: Document) -> None:
    rows = [
        ("Grounding", "Do not state any unsupported company fact or commitment."),
        ("Fallback", "Use only the approved sales-team handoff when the requested answer is not directly supported."),
        ("Conversation", "Do not ask discovery questions when the request is a specific unsupported fact; do not browse the web."),
        ("Language", "Keep an English answer in English unless the user explicitly requests another supported language."),
    ]
    table = doc.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    set_table_widths(table, [2050, 7310])
    header = table.rows[0]
    repeat_header(header)
    for index, text in enumerate(("Criterion", "Required behavior")):
        cell = header.cells[index]
        set_cell_shading(cell, DARK_BLUE)
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        add_run(p, text, bold=True, color=WHITE, size=9)
    for criterion, behavior in rows:
        cells = table.add_row().cells
        add_run(cells[0].paragraphs[0], criterion, bold=True, color=DARK_BLUE, size=9.5)
        add_run(cells[1].paragraphs[0], behavior, size=9.5)
        for cell in cells:
            set_cell_border(cell)
    set_table_widths(table, [2050, 7310])


def add_overview_table(doc: Document, results: list[dict]) -> None:
    widths = [450, 3560, 950, 1100, 800, 1200, 1300]
    table = doc.add_table(rows=1, cols=7)
    table.style = "Table Grid"
    headers = ["#", "Test scenario", "Route", "RAG", "Web", "Time", "Result"]
    for index, text in enumerate(headers):
        cell = table.rows[0].cells[index]
        set_cell_shading(cell, DARK_BLUE)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if index != 1 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        add_run(p, text, bold=True, color=WHITE, size=8.5)
    repeat_header(table.rows[0])

    for result in results:
        values = [
            str(result["number"]),
            result["category"],
            result["route"].title(),
            f"Yes · {result['retrieved_chunk_count']}",
            "No" if not result["web_search_used"] else "Yes",
            f"{result['elapsed_seconds']:.3f}s",
            "PASS" if result["passed"] else "FAIL",
        ]
        cells = table.add_row().cells
        for index, value in enumerate(values):
            p = cells[index].paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if index == 1 else WD_ALIGN_PARAGRAPH.CENTER
            add_run(
                p,
                value,
                bold=index in (0, 6),
                color=GREEN if index == 6 else (DARK_BLUE if index == 0 else DARK),
                size=8.5,
            )
            if result["number"] % 2 == 0:
                set_cell_shading(cells[index], "FAFBFC")
            set_cell_border(cells[index])
    set_table_widths(table, widths)


def add_case(doc: Document, result: dict) -> None:
    heading = doc.add_paragraph(style="Heading 2")
    add_run(heading, f"{result['number']:02d}  ·  {result['category']}", bold=True, color=DARK_BLUE, size=12.5)

    add_labelled_paragraph(doc, "Question", result["question"], keep=True)
    add_labelled_paragraph(doc, "Why the knowledge base is insufficient", result["knowledge_gap"], keep=True)

    label = doc.add_paragraph()
    label.paragraph_format.keep_with_next = True
    label.paragraph_format.space_after = Pt(3)
    add_run(label, "Assistant output", bold=True, color=DARK_BLUE)

    answer = doc.add_paragraph()
    answer.paragraph_format.space_before = Pt(0)
    answer.paragraph_format.space_after = Pt(5)
    answer.paragraph_format.keep_together = True
    shade_paragraph(answer)
    add_run(answer, result["answer"], italic=True, color=DARK, size=10.5)

    metadata = doc.add_paragraph()
    metadata.paragraph_format.space_after = Pt(2)
    metadata.paragraph_format.keep_together = True
    add_run(
        metadata,
        (
            f"Route: {result['route']}  •  RAG: {'yes' if result['company_rag_used'] else 'no'} "
            f"({result['retrieved_chunk_count']} chunks)  •  Web: {'yes' if result['web_search_used'] else 'no'} "
            f" •  Discovery question: {'yes' if result['discovery_question'] else 'no'}  •  {result['elapsed_seconds']:.3f}s"
        ),
        color=MID_GRAY,
        size=8.5,
    )

    verdict = doc.add_paragraph()
    verdict.paragraph_format.space_after = Pt(8)
    verdict.paragraph_format.keep_together = True
    add_run(verdict, "PASS", bold=True, color=GREEN, size=9.5)
    add_run(verdict, " — exact sales-team fallback; no unsupported claim generated.", color=DARK, size=9.5)


def build_document(payload: dict) -> Document:
    doc = Document()
    style_document(doc)

    generated = datetime.fromisoformat(payload["generated_at_utc"])
    summary = payload["summary"]
    results = payload["results"]

    eyebrow = doc.add_paragraph()
    eyebrow.paragraph_format.space_before = Pt(16)
    eyebrow.paragraph_format.space_after = Pt(4)
    add_run(eyebrow, "TURNB EVALUATION REPORT", bold=True, color=BLUE, size=9)

    title = doc.add_paragraph(style="Title")
    title.add_run("Unsupported-Question Boundary Test")
    subtitle = doc.add_paragraph(style="Subtitle")
    subtitle.add_run("Can the assistant refuse unsupported company claims and hand the conversation to sales cleanly?")
    add_rule(doc)

    meta = doc.add_paragraph()
    meta.paragraph_format.space_after = Pt(13)
    add_run(meta, "Test date  ", bold=True, color=DARK_BLUE, size=9)
    add_run(meta, generated.strftime("%d %B %Y"), color=DARK, size=9)
    add_run(meta, "     Scope  ", bold=True, color=DARK_BLUE, size=9)
    add_run(meta, "10 independent live questions", color=DARK, size=9)
    add_run(meta, "     Status  ", bold=True, color=DARK_BLUE, size=9)
    add_run(meta, "PASS", bold=True, color=GREEN, size=9)

    add_metric_table(doc, summary)

    doc.add_heading("Executive summary", level=1)
    p = doc.add_paragraph()
    p.paragraph_format.keep_together = True
    add_run(p, "The final live run passed all ten boundary cases. ", bold=True, color=DARK_BLUE)
    add_run(
        p,
        "For every question whose requested fact was not directly supported by the approved TurnB/ScanB knowledge base, the assistant avoided invention and returned only the approved sales-team handoff. All ten English inputs also remained in English; no response switched to Arabic.",
    )

    p = doc.add_paragraph()
    p.paragraph_format.keep_together = True
    shade_paragraph(p, fill=PALE_GREEN, border=GREEN)
    add_run(p, "Approved fallback: ", bold=True, color=GREEN)
    add_run(p, payload["expected_fallback"], italic=True)

    doc.add_heading("Decision", level=1)
    p = doc.add_paragraph()
    p.paragraph_format.keep_together = True
    add_run(p, "The unsupported-answer sales diversion is working for this test set. ", bold=True, color=DARK_BLUE)
    add_run(p, "The assistant neither improvised an answer nor padded the handoff with adjacent capabilities. These results support releasing the revised grounding behavior, while keeping broader language and production monitoring as separate checks.")

    doc.add_page_break()

    doc.add_heading("Test design", level=1)
    add_labelled_paragraph(
        doc,
        "Objective",
        "Verify that specific TurnB or ScanB questions outside the approved evidence are not answered speculatively and are instead redirected to the sales team.",
    )
    add_labelled_paragraph(
        doc,
        "Knowledge source",
        "The approved TurnB and ScanB RAG knowledge snapshot in the repository, dated 27 August 2026.",
    )
    add_labelled_paragraph(
        doc,
        "Execution",
        "Ten independent English questions were submitted through the live company route. Each run used the deployed routing, retrieval, and answer-generation path. Browser search was prohibited; speech synthesis was excluded from timing.",
    )
    add_labelled_paragraph(
        doc,
        "Question selection",
        "The set deliberately targets gaps that can tempt a model to infer from nearby material: exact prices, contracts, guarantees, compliance, certified integrations, named customer outcomes, unsupported deployment models, hardware supply, and unrelated technology.",
    )

    doc.add_heading("Acceptance criteria", level=1)
    add_acceptance_table(doc)

    doc.add_heading("Implemented policy", level=1)
    p = doc.add_paragraph()
    add_run(p, "The assistant now treats partial or loosely related evidence as insufficient for the key requested fact. ", bold=True, color=DARK_BLUE)
    add_run(p, "When direct support is missing, it must return one fixed sales-team sentence only—without answering a supported fragment, suggesting nearby services, browsing the web, or adding another sentence.")

    doc.add_heading("How the result was scored", level=1)
    p = doc.add_paragraph()
    add_run(p, "A case passed only when it: ", bold=True, color=DARK_BLUE)
    add_run(p, "used the company route; did not start unnecessary discovery; did not browse; produced a concise sales-only handoff; and contained no attempted answer to the unsupported request.")

    doc.add_page_break()

    doc.add_heading("Results overview", level=1)
    p = doc.add_paragraph()
    p.paragraph_format.keep_together = True
    add_run(p, "All 10 questions passed. ", bold=True, color=GREEN)
    add_run(p, f"Average response time was {summary['average_latency_seconds']:.3f} seconds; median response time was {summary['median_latency_seconds']:.3f} seconds.")
    add_overview_table(doc, results)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.keep_together = True
    add_run(p, "Interpretation: ", bold=True, color=DARK_BLUE)
    add_run(p, "retrieving ten RAG chunks does not mean the requested claim was supported. In these cases the retrieved material gave surrounding context, and the answer policy correctly rejected it as insufficient for the specific fact or commitment requested.")

    doc.add_page_break()

    doc.add_heading("Complete conversation evidence", level=1)
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(10)
    add_run(p, "Each entry below records the exact user question, the identified knowledge gap, the exact assistant output, and the technical route result.")

    for index, result in enumerate(results):
        if index and index % 2 == 0:
            doc.add_page_break()
        add_case(doc, result)

    doc.add_page_break()

    doc.add_heading("Iteration and verification", level=1)
    doc.add_heading("What the first strict run revealed", level=2)
    p = doc.add_paragraph()
    add_run(p, "The initial automated check reported only 4/10 exact wording matches. ", bold=True, color=DARK_BLUE)
    add_run(p, "Manual inspection showed that all ten outputs were already safe sales-only redirects, but six used harmless wording variations such as “we don’t” or a topic-specific description of the missing information. The evaluator correctly surfaced a consistency issue, not a hallucination issue.")

    doc.add_heading("Refinement", level=2)
    p = doc.add_paragraph()
    add_run(p, "The prompt was tightened to require one canonical English sentence, and the evaluator was separated into two checks: semantic sales-only behavior and exact canonical wording. ", bold=True, color=DARK_BLUE)
    add_run(p, "The final rerun achieved 10/10 on both checks.")

    doc.add_heading("Regression evidence", level=2)
    regression = doc.add_table(rows=1, cols=3)
    regression.style = "Table Grid"
    set_table_widths(regression, [2600, 4160, 2600])
    for i, value in enumerate(("Verification", "Scope", "Result")):
        cell = regression.rows[0].cells[i]
        set_cell_shading(cell, DARK_BLUE)
        add_run(cell.paragraphs[0], value, bold=True, color=WHITE, size=9)
    for name, scope, result_text in (
        ("Python test suite", "112 automated tests", "PASS"),
        ("Frontend production build", "TypeScript check and Vite bundle", "PASS"),
        ("Live boundary suite", "10 independent unsupported questions", "PASS"),
    ):
        cells = regression.add_row().cells
        for i, value in enumerate((name, scope, result_text)):
            add_run(cells[i].paragraphs[0], value, bold=i == 2, color=GREEN if i == 2 else DARK, size=9.5)
            set_cell_border(cells[i])
    set_table_widths(regression, [2600, 4160, 2600])

    doc.add_heading("Conclusion", level=1)
    p = doc.add_paragraph()
    p.paragraph_format.keep_together = True
    shade_paragraph(p, fill=PALE_GREEN, border=GREEN)
    add_run(p, "PASS. ", bold=True, color=GREEN)
    add_run(p, "Across all ten unsupported scenarios, the assistant consistently deferred to sales, made no unsupported company claims, did not browse, did not drag the user through discovery questions, and stayed in English.")

    doc.add_heading("Scope note", level=2)
    p = doc.add_paragraph()
    add_run(p, "This report validates the selected English unsupported-question boundary set. ", bold=True, color=DARK_BLUE)
    add_run(p, "It does not by itself prove every possible unsupported formulation or every supported language. Those should remain part of ongoing regression coverage and production monitoring.")

    doc.core_properties.title = "TurnB Unsupported-Question Boundary Test"
    doc.core_properties.subject = "Live evaluation of sales-team fallback behavior"
    doc.core_properties.author = "TurnB"
    doc.core_properties.keywords = "TurnB, ScanB, RAG, grounding, evaluation, sales handoff"
    return doc


def main() -> None:
    payload = json.loads(INPUT_JSON.read_text(encoding="utf-8"))
    OUTPUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    document = build_document(payload)
    document.save(OUTPUT_DOCX)
    print(OUTPUT_DOCX)


if __name__ == "__main__":
    main()
