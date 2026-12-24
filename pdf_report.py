from __future__ import annotations

import io
import math
from datetime import datetime
from pathlib import Path
from typing import Sequence
from xml.sax.saxutils import escape

import reportlab
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


NAVY = colors.HexColor("#102D4C")
BLUE = colors.HexColor("#2563EB")
LIGHT_BLUE = colors.HexColor("#EAF3FF")
INK = colors.HexColor("#17324D")
MUTED = colors.HexColor("#526B83")
BORDER = colors.HexColor("#D5E2EF")
DISCLAIMER = (
    "This application is developed for educational and research purposes only. "
    "Its predictions are not medical diagnoses. Please consult a qualified "
    "radiologist or healthcare professional for medical interpretation."
)
MANUAL_CONFIRMATION_NOTE = (
    "Manual user confirmation; not automatically verified as an MRI"
)


def _register_report_font() -> str:
    font_name = "BrainMRI-Vera"
    if font_name not in pdfmetrics.getRegisteredFontNames():
        font_path = Path(reportlab.__file__).parent / "fonts" / "Vera.ttf"
        pdfmetrics.registerFont(TTFont(font_name, str(font_path)))
    return font_name


def build_prediction_pdf(
    result: dict,
    class_names: Sequence[str],
) -> bytes:
    if len(class_names) != 4:
        raise ValueError("Exactly four category names are required.")

    required_fields = {
        "filename",
        "predicted_class",
        "confidence",
        "probabilities",
        "timestamp",
        "image_dimensions",
    }
    missing_fields = required_fields.difference(result)
    if missing_fields:
        raise ValueError(
            "Prediction result is missing: " + ", ".join(sorted(missing_fields))
        )
    probabilities = result["probabilities"]
    if not isinstance(probabilities, (list, tuple)) or len(probabilities) != 4:
        raise ValueError("Prediction report requires four category scores.")

    try:
        scores = [float(score) for score in probabilities]
        confidence = float(result["confidence"])
        width, height = result["image_dimensions"]
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Prediction report contains invalid result values.") from None

    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
        raise ValueError("Prediction report contains an invalid probability score.")
    if not math.isclose(sum(scores), 1.0, abs_tol=1e-3):
        raise ValueError("Prediction probabilities must sum to 1.")
    if (
        not math.isfinite(confidence)
        or not 0 <= confidence <= 1
        or not math.isclose(confidence, max(scores), abs_tol=1e-6)
    ):
        raise ValueError("Prediction confidence does not match the category scores.")
    if (
        not isinstance(width, int)
        or isinstance(width, bool)
        or width < 1
        or not isinstance(height, int)
        or isinstance(height, bool)
        or height < 1
    ):
        raise ValueError("Uploaded image dimensions are invalid.")
    predicted_class = result["predicted_class"]
    if predicted_class not in class_names:
        raise ValueError("Predicted category is not in the supported class mapping.")
    if class_names[int(max(range(len(scores)), key=scores.__getitem__))] != predicted_class:
        raise ValueError("Predicted category does not match the highest model score.")
    review_status = result.get("review_status", MANUAL_CONFIRMATION_NOTE)
    if not isinstance(review_status, str) or not review_status.strip():
        raise ValueError("Prediction report review status must be non-empty text.")

    predicted_index = class_names.index(predicted_class)
    alternative_index = max(
        (index for index in range(len(scores)) if index != predicted_index),
        key=scores.__getitem__,
    )
    review_summary = (
        f"The CNN's highest output score is {predicted_class} "
        f"({confidence * 100:.2f}%). The next-highest score is for "
        f"{class_names[alternative_index]} "
        f"({scores[alternative_index] * 100:.2f}%). These are model outputs "
        "only; the image was not automatically verified as an MRI, and this "
        "result is not a diagnosis."
    )

    font_name = _register_report_font()
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            "MRIReportTitle",
            parent=styles["Title"],
            fontName=font_name,
            fontSize=19,
            leading=23,
            textColor=colors.white,
            alignment=TA_LEFT,
            spaceAfter=0,
        )
    )
    styles.add(
        ParagraphStyle(
            "MRIReportHeading",
            parent=styles["Heading2"],
            fontName=font_name,
            fontSize=12,
            leading=15,
            textColor=NAVY,
            spaceBefore=7,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            "MRIReportBody",
            parent=styles["BodyText"],
            fontName=font_name,
            fontSize=9,
            leading=13,
            textColor=INK,
        )
    )
    styles.add(
        ParagraphStyle(
            "MRIReportSmall",
            parent=styles["BodyText"],
            fontName=font_name,
            fontSize=8,
            leading=11,
            textColor=MUTED,
        )
    )
    styles.add(
        ParagraphStyle(
            "MRIReportLogo",
            parent=styles["BodyText"],
            fontName=font_name,
            fontSize=8,
            leading=11,
            textColor=colors.white,
            alignment=TA_CENTER,
        )
    )

    buffer = io.BytesIO()
    left_margin = 18 * mm
    right_margin = 18 * mm
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=right_margin,
        leftMargin=left_margin,
        topMargin=17 * mm,
        bottomMargin=17 * mm,
        title="Brain MRI Review Assistant prediction report",
        author="Brain MRI Review Assistant",
        pageCompression=0,
    )

    project_title = Paragraph(
        "Brain MRI Review Assistant<br/><font size='9'>Prediction report · educational research prototype</font>",
        styles["MRIReportTitle"],
    )
    logo_placeholder = Paragraph("LOGO<br/>PLACEHOLDER", styles["MRIReportLogo"])
    header = Table(
        [[project_title, logo_placeholder]],
        colWidths=[document.width - 28 * mm, 28 * mm],
        rowHeights=[25 * mm],
    )
    header.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (0, 0), 8 * mm),
                ("RIGHTPADDING", (0, 0), (0, 0), 5 * mm),
                ("LEFTPADDING", (1, 0), (1, 0), 2 * mm),
                ("RIGHTPADDING", (1, 0), (1, 0), 2 * mm),
                ("BOX", (1, 0), (1, 0), 0.7, colors.HexColor("#A9C8E6")),
            ]
        )
    )

    generation_time = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    score_rows = [["MRI category", "Model output score"]]
    score_rows.extend(
        [
            [
                Paragraph(escape(str(class_name)), styles["MRIReportBody"]),
                Paragraph(f"{score * 100:.2f}%", styles["MRIReportBody"]),
            ]
            for class_name, score in zip(class_names, scores)
        ]
    )
    score_table = Table(score_rows, colWidths=[document.width * 0.64, document.width * 0.36])
    score_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BLUE),
                ("TEXTCOLOR", (0, 0), (-1, 0), NAVY),
                ("FONTNAME", (0, 0), (-1, -1), font_name),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("LEADING", (0, 0), (-1, -1), 13),
                ("ALIGN", (1, 1), (1, -1), "RIGHT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BLUE]),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )

    metadata = [
        ["Report generated", generation_time],
        ["Prediction time", escape(str(result["timestamp"]))],
        ["Uploaded image filename", escape(str(result["filename"]))],
        ["Uploaded image dimensions", f"{width} × {height} pixels"],
        ["CNN model input", "224 × 224 × 3 RGB"],
        ["Model", "Existing custom CNN · TensorFlow / Keras"],
        ["Review status", escape(review_status)],
    ]
    metadata_table = Table(
        [
            [
                Paragraph(f"<b>{escape(label)}</b>", styles["MRIReportBody"]),
                Paragraph(value, styles["MRIReportBody"]),
            ]
            for label, value in metadata
        ],
        colWidths=[document.width * 0.34, document.width * 0.66],
    )
    metadata_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, -2), 0.35, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )

    story = [
        header,
        Spacer(1, 8 * mm),
        Paragraph("Prediction summary", styles["MRIReportHeading"]),
        Paragraph(
            f"<b>Predicted category:</b> {escape(str(predicted_class))}<br/>"
            f"<b>Model confidence score:</b> {confidence * 100:.2f}%",
            styles["MRIReportBody"],
        ),
        Spacer(1, 3 * mm),
        Paragraph(
            "AI-generated preliminary review summary",
            styles["MRIReportHeading"],
        ),
        Paragraph(
            escape(review_summary)
            + " This summary is automatically assembled from the actual CNN "
            "scores; it is not a free-form medical interpretation.",
            styles["MRIReportBody"],
        ),
        Spacer(1, 4 * mm),
        Paragraph("Scores for all categories", styles["MRIReportHeading"]),
        score_table,
        Spacer(1, 5 * mm),
        Paragraph("Image and model information", styles["MRIReportHeading"]),
        metadata_table,
        Spacer(1, 6 * mm),
        HRFlowable(width="100%", thickness=0.7, color=BLUE),
        Spacer(1, 3 * mm),
        Paragraph("Important limitation", styles["MRIReportHeading"]),
        Paragraph(
            "This report contains model output for an educational demonstration. "
            "The upload was manually confirmed by the user and was not automatically "
            "verified as an MRI. Model confidence is not clinical certainty.",
            styles["MRIReportBody"],
        ),
        Spacer(1, 2 * mm),
        Paragraph(escape(DISCLAIMER), styles["MRIReportSmall"]),
    ]

    def draw_page_number(canvas, doc) -> None:
        canvas.saveState()
        canvas.setStrokeColor(BORDER)
        canvas.line(left_margin, 12 * mm, A4[0] - right_margin, 12 * mm)
        canvas.setFont(font_name, 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(left_margin, 8 * mm, "Educational research prototype")
        canvas.drawRightString(A4[0] - right_margin, 8 * mm, f"Page {doc.page}")
        canvas.restoreState()

    document.build(
        story,
        onFirstPage=draw_page_number,
        onLaterPages=draw_page_number,
    )
    return buffer.getvalue()
