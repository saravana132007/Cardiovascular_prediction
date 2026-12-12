"""
PDF Clinical Assessment Report Generator using fpdf2.
Produces an elegant, publication-quality 1-page health report.
"""

import time
from fpdf import FPDF


class ClinicalReportPDF(FPDF):
    def header(self):
        # Header banner
        self.set_fill_color(13, 148, 136)  # Teal #0d9488
        self.rect(0, 0, 210, 22, "F")
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(255, 255, 255)
        self.set_xy(10, 6)
        self.cell(190, 8, "CARDIOVASCULAR HEALTH ANALYTICS - CLINICAL RISK SUMMARY", align="L")
        self.set_font("Helvetica", "", 9)
        self.set_xy(10, 13)
        self.cell(190, 6, "AI-Assisted Decision Support | Research & Screening Report", align="L")
        self.ln(12)

    def footer(self):
        self.set_y(-18)
        self.set_font("Helvetica", "I", 7.5)
        self.set_text_color(120, 120, 120)
        self.cell(0, 4, "DISCLAIMER: This computational report is for educational and screening purposes only.", align="C")
        self.ln(4)
        self.cell(0, 4, "It does not replace clinical consultation, laboratory diagnostics, or physician judgment.", align="C")


def generate_patient_pdf_report(patient_dict, prediction_result):
    """
    Generates a standardized 1-page PDF cardiovascular risk report as raw bytes.
    """
    pdf = ClinicalReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=False)
    pdf.add_page()

    # Patient Demographic Banner
    pdf.set_y(26)
    pdf.set_fill_color(248, 250, 252)
    pdf.set_draw_color(226, 232, 240)
    pdf.rect(10, 26, 190, 24, "FD")

    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(30, 41, 59)
    pdf.set_xy(14, 28)
    pdf.cell(90, 5, "PATIENT CLINICAL PROFILE", ln=False)
    pdf.set_font("Helvetica", "", 8.5)
    pdf.set_text_color(100, 116, 139)
    pdf.cell(90, 5, f"Report Date: {time.strftime('%b %d, %Y - %H:%M')}", align="R")

    # Patient info grid
    pdf.set_text_color(51, 65, 85)
    pdf.set_xy(14, 35)
    gender_lbl = "Female" if patient_dict.get("gender") == 1 else "Male"
    age_lbl = f"{patient_dict.get('age_years', 50):.0f} yrs"
    ht_lbl = f"{patient_dict.get('height', 165)} cm"
    wt_lbl = f"{patient_dict.get('weight', 70)} kg"
    bmi_lbl = f"{prediction_result.get('calculated_bmi', 25.0):.1f} kg/m²"

    pdf.cell(38, 5, f"Age: {age_lbl}", ln=False)
    pdf.cell(38, 5, f"Sex: {gender_lbl}", ln=False)
    pdf.cell(38, 5, f"Height: {ht_lbl}", ln=False)
    pdf.cell(38, 5, f"Weight: {wt_lbl}", ln=False)
    pdf.cell(38, 5, f"BMI: {bmi_lbl}", ln=True)

    pdf.set_xy(14, 41)
    bp_lbl = f"{patient_dict.get('ap_hi')}/{patient_dict.get('ap_lo')} mmHg"
    chol_map = {1: "Normal", 2: "Above Normal", 3: "Well Above"}
    chol_lbl = chol_map.get(patient_dict.get("cholesterol", 1), "Normal")
    gluc_lbl = chol_map.get(patient_dict.get("gluc", 1), "Normal")
    smoke_lbl = "Yes" if patient_dict.get("smoke") == 1 else "No"
    active_lbl = "Active" if patient_dict.get("active", 1) == 1 else "Sedentary"

    pdf.cell(48, 5, f"BP: {bp_lbl}", ln=False)
    pdf.cell(48, 5, f"Cholesterol: {chol_lbl}", ln=False)
    pdf.cell(48, 5, f"Glucose: {gluc_lbl}", ln=False)
    pdf.cell(24, 5, f"Smoker: {smoke_lbl}", ln=False)
    pdf.cell(22, 5, f"Activity: {active_lbl}", ln=True)

    # Risk Assessment Box
    pdf.set_y(54)
    prob = prediction_result.get("probability_percent", 50.0)
    tier = prediction_result.get("risk_tier", "Moderate Risk")
    
    # Tier colors
    if prob < 25:
        box_r, box_g, box_b = 209, 250, 229  # light green
        border_r, border_g, border_b = 16, 185, 129
        text_r, text_g, text_b = 6, 95, 70
    elif prob < 50:
        box_r, box_g, box_b = 254, 243, 199  # light yellow
        border_r, border_g, border_b = 245, 158, 11
        text_r, text_g, text_b = 146, 64, 14
    elif prob < 75:
        box_r, box_g, box_b = 255, 237, 213  # light orange
        border_r, border_g, border_b = 249, 115, 22
        text_r, text_g, text_b = 154, 52, 18
    else:
        box_r, box_g, box_b = 254, 226, 226  # light red
        border_r, border_g, border_b = 239, 68, 68
        text_r, text_g, text_b = 153, 27, 27

    pdf.set_fill_color(box_r, box_g, box_b)
    pdf.set_draw_color(border_r, border_g, border_b)
    pdf.rect(10, 54, 190, 28, "FD")

    pdf.set_xy(14, 58)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(text_r, text_g, text_b)
    pdf.cell(100, 6, f"ESTIMATED CARDIOVASCULAR RISK: {tier.upper()}", ln=False)
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(80, 6, f"{prob:.1f}%", align="R", ln=True)

    pdf.set_xy(14, 68)
    pdf.set_font("Helvetica", "", 8.5)
    desc = prediction_result.get("risk_description", "")
    pdf.multi_cell(180, 4.5, desc)

    # Flagged Clinical Factors Section
    pdf.set_y(86)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(190, 6, "IDENTIFIED CLINICAL RISK FACTORS", ln=True)
    pdf.line(10, 92, 200, 92)
    pdf.ln(2)

    pdf.set_font("Helvetica", "", 9)
    flagged = prediction_result.get("flagged_risk_factors", [])
    if flagged:
        for f in flagged:
            pdf.set_x(14)
            pdf.set_text_color(185, 28, 28)
            pdf.cell(4, 5.5, "-", ln=False)
            pdf.set_text_color(51, 65, 85)
            pdf.cell(170, 5.5, f, ln=True)
    else:
        pdf.set_x(14)
        pdf.set_text_color(22, 101, 52)
        pdf.cell(170, 5.5, "No critical clinical or behavioral risk indicators were flagged.", ln=True)

    # Recommendations Section
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(190, 6, "EVIDENCE-BASED PREVENTIVE GUIDELINES", ln=True)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(2)

    pdf.set_font("Helvetica", "", 9)
    recs = prediction_result.get("clinical_recommendations", [])
    for idx, r in enumerate(recs, 1):
        pdf.set_x(14)
        pdf.set_text_color(13, 148, 136)
        pdf.cell(6, 5.5, f"{idx}.", ln=False)
        pdf.set_text_color(51, 65, 85)
        pdf.cell(170, 5.5, r, ln=True)

    # Key Diagnostic Model Details Box
    pdf.set_y(180)
    pdf.set_fill_color(241, 245, 249)
    pdf.set_draw_color(203, 213, 225)
    pdf.rect(10, 180, 190, 32, "FD")

    pdf.set_xy(14, 183)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(180, 5, "ANALYTIC MODEL & STATISTICAL METRICS", ln=True)
    pdf.set_font("Helvetica", "", 8)
    pdf.set_xy(14, 190)
    pdf.cell(90, 4.5, f"Algorithm: {prediction_result.get('model_used', 'Random Forest')}", ln=False)
    pdf.cell(90, 4.5, "Screening Validation Accuracy: ~73.3%", ln=True)
    pdf.set_xy(14, 195)
    pdf.cell(90, 4.5, "Area Under ROC Curve (ROC-AUC): 0.7992", ln=False)
    pdf.cell(90, 4.5, "Derivation Cohort: 70,000 Patient Examinations", ln=True)
    pdf.set_xy(14, 200)
    pdf.cell(90, 4.5, f"Pulse Pressure: {prediction_result.get('pulse_pressure', 40):.0f} mmHg", ln=False)
    pdf.cell(90, 4.5, f"Mean Arterial Pressure (MAP): {prediction_result.get('map', 93):.1f} mmHg", ln=True)

    # Responsible AI Notice Box
    pdf.set_y(218)
    pdf.set_draw_color(252, 211, 77)
    pdf.set_fill_color(254, 252, 232)
    pdf.rect(10, 218, 190, 40, "FD")

    pdf.set_xy(14, 221)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(161, 98, 7)
    pdf.cell(180, 4.5, "CRITICAL RESPONSIBLE AI & CLINICAL USAGE NOTICE", ln=True)
    pdf.set_font("Helvetica", "", 7.5)
    pdf.set_text_color(113, 63, 18)
    notice_text = (
        "This automated prediction system is designed strictly as an educational and preventive screening aid. "
        "It does not incorporate 12-lead electrocardiography (ECG), coronary angiography, cardiac troponin, "
        "or physician auscultation. A score of 'Low Estimated Risk' does not guarantee the complete absence "
        "of coronary artery disease, nor does an 'Elevated' result confirm an acute cardiac event. "
        "Always seek direct medical evaluation from a board-certified physician or emergency medical services "
        "if experiencing chest discomfort, dyspnea, radiating arm pain, or palpitations."
    )
    pdf.set_xy(14, 227)
    pdf.multi_cell(182, 3.8, notice_text)

    # Output bytes
    return bytes(pdf.output())
