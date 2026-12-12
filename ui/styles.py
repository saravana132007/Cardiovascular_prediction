"""
Cardiovascular Disease Prediction - CSS Design System & Theme Styles
Provides high-end medical/clinical dashboard aesthetics with SVG icons,
glowing status dots, polished glassmorphism cards, and responsive styling.
"""

CUSTOM_CSS = """
<style>
    /* Google Fonts Import */
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    }

    /* Main Container Padding */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1200px;
    }

    /* Brand Logo & Icon Styling */
    .brand-logo-container {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 6px;
    }

    .brand-logo-icon {
        width: 36px;
        height: 36px;
        border-radius: 10px;
        background: linear-gradient(135deg, #0d9488 0%, #0284c7 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 4px 12px rgba(13, 148, 136, 0.3);
        color: #ffffff;
    }

    .brand-logo-icon svg {
        width: 20px;
        height: 20px;
        stroke: #ffffff;
    }

    /* Hero Header Container */
    .hero-container {
        background: linear-gradient(135deg, #094d46 0%, #0f766e 40%, #0369a1 75%, #1e3a8a 100%);
        border-radius: 16px;
        padding: 28px 32px;
        color: #ffffff;
        margin-bottom: 24px;
        box-shadow: 0 10px 25px -5px rgba(13, 148, 136, 0.28);
        position: relative;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.12);
    }

    .hero-header-top {
        display: flex;
        align-items: center;
        gap: 14px;
        margin-bottom: 8px;
    }

    .hero-ecg-icon {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 44px;
        height: 44px;
        border-radius: 12px;
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.25);
        color: #ffffff;
    }

    .hero-ecg-icon svg {
        width: 26px;
        height: 26px;
        stroke: #ffffff;
    }

    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.025em;
        line-height: 1.15;
    }

    .hero-subtitle {
        font-size: 1.02rem;
        opacity: 0.94;
        margin-top: 6px;
        margin-bottom: 20px;
        max-width: 800px;
        font-weight: 400;
        line-height: 1.55;
    }

    /* Headline Metric Cards Grid */
    .hero-metrics {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
        gap: 14px;
        margin-top: 10px;
    }

    .hero-stat-card {
        background: rgba(255, 255, 255, 0.12);
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-radius: 12px;
        padding: 12px 18px;
        transition: transform 0.2s ease, background 0.2s ease;
    }

    .hero-stat-card:hover {
        transform: translateY(-2px);
        background: rgba(255, 255, 255, 0.18);
    }

    .hero-stat-value {
        font-size: 1.45rem;
        font-weight: 800;
        color: #ffffff;
        line-height: 1.2;
        letter-spacing: -0.01em;
    }

    .hero-stat-label {
        font-size: 0.75rem;
        color: rgba(255, 255, 255, 0.85);
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 600;
        margin-top: 2px;
    }

    /* Modern Status Indicator Dot */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 4px 10px;
        border-radius: 9999px;
        font-size: 0.8rem;
        font-weight: 600;
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.3);
        color: #10b981;
    }

    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #10b981;
        box-shadow: 0 0 8px #10b981;
        animation: pulse-ring 2s infinite;
    }

    .status-dot-amber {
        background-color: #f59e0b;
        box-shadow: 0 0 8px #f59e0b;
    }

    .status-dot-red {
        background-color: #ef4444;
        box-shadow: 0 0 8px #ef4444;
    }

    @keyframes pulse-ring {
        0% { transform: scale(0.95); opacity: 0.85; }
        50% { transform: scale(1.15); opacity: 1; }
        100% { transform: scale(0.95); opacity: 0.85; }
    }

    /* Content Cards */
    .card-box {
        background: var(--background-color, #ffffff);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 14px;
        padding: 22px;
        box-shadow: 0 4px 14px 0 rgba(0, 0, 0, 0.04);
        margin-bottom: 18px;
    }

    /* Flagged Clinical Factor Tags */
    .flagged-item-box {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 8px 14px;
        margin: 6px 0;
        background: rgba(239, 68, 68, 0.07);
        border-left: 3px solid #ef4444;
        border-radius: 0 8px 8px 0;
        font-size: 0.88rem;
        font-weight: 600;
        color: #991b1b;
    }

    .healthy-item-box {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 10px 14px;
        margin: 6px 0;
        background: rgba(16, 185, 129, 0.08);
        border-left: 3px solid #10b981;
        border-radius: 0 8px 8px 0;
        font-size: 0.88rem;
        font-weight: 500;
        color: #065f46;
    }

    /* Disclaimer Notice Card */
    .disclaimer-card {
        background: rgba(245, 158, 11, 0.07);
        border: 1px solid rgba(245, 158, 11, 0.3);
        border-left: 4px solid #f59e0b;
        border-radius: 10px;
        padding: 16px 20px;
        color: #92400e;
        font-size: 0.86rem;
        line-height: 1.55;
        margin-top: 24px;
        margin-bottom: 16px;
    }

    .disclaimer-title {
        font-weight: 700;
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 4px;
        color: #78350f;
    }

    /* App Footer */
    .app-footer {
        text-align: center;
        padding: 24px 0 12px 0;
        color: #94a3b8;
        font-size: 0.82rem;
        border-top: 1px solid rgba(148, 163, 184, 0.2);
        margin-top: 36px;
    }

    /* Responsive Mobile Adjustments */
    @media (max-width: 640px) {
        .hero-title { font-size: 1.6rem; }
        .hero-metrics { grid-template-columns: 1fr; }
        .block-container { padding-left: 1rem; padding-right: 1rem; }
    }
</style>
"""


def apply_custom_css():
    """Injects custom CSS stylesheets into Streamlit session."""
    import streamlit as st
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
