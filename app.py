import base64
import io
import os
import re
from collections import defaultdict
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

try:
    from deep_translator import GoogleTranslator
    HAS_TRANSLATOR = True
except Exception:
    HAS_TRANSLATOR = False

try:
    import easyocr
    HAS_EASYOCR = True
except Exception:
    HAS_EASYOCR = False

# ==============================================================================
# 1. CẤU HÌNH TRANG & HỆ THỐNG THIẾT KẾ XANH NAVY CHUẨN SAAS (ZERO-EMOJI UI)
# ==============================================================================
st.set_page_config(
    page_title="Hệ thống Đánh giá Ảo / Seeding",
    page_icon="https://cdn-icons-png.flaticon.com/512/9502/9502265.png",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Bộ biểu tượng SVG nét mảnh đồng bộ (thay thế hoàn toàn emoji)
SVG_ICONS = {
    "shield": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>',
    "scan": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><line x1="7" y1="12" x2="17" y2="12"/></svg>',
    "scale": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/></svg>',
    "file": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>',
    "check": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
    "alert": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    "layers": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "award": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="8" r="6"/><path d="M15.477 12.89 17 22l-5-3-5 3 1.523-9.11"/></svg>',
    "search": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>',
}


@st.cache_data(show_spinner=False)
def find_hero_video_b64():
    """Tự động tìm tệp video bìa (.mp4) trong thư mục dự án hoặc thư mục assets/."""
    candidates = [
        os.path.join(BASE_DIR, "hero_bg.mp4"),
        os.path.join(BASE_DIR, "bg.mp4"),
        os.path.join(BASE_DIR, "cover.mp4"),
        os.path.join(BASE_DIR, "assets", "hero_bg.mp4"),
        os.path.join(BASE_DIR, "assets", "bg.mp4"),
    ]
    try:
        for fn in os.listdir(BASE_DIR):
            if fn.lower().endswith(".mp4"):
                candidates.append(os.path.join(BASE_DIR, fn))
    except Exception:
        pass

    for path in candidates:
        if os.path.isfile(path):
            try:
                if os.path.getsize(path) / (1024 * 1024) <= 25.0:
                    with open(path, "rb") as vf:
                        return base64.b64encode(vf.read()).decode("utf-8"), os.path.basename(path)
            except Exception:
                continue
    return None, None


CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@300;400;500;600;700;800&display=swap');

    :root {
        --navy-950: #061326;
        --navy-900: #0A1E3D;
        --navy-800: #102A52;
        --navy-700: #1A3D73;
        --navy-100: #EBF1FA;
        --navy-50:  #F4F7FC;
        --bg-page:  #F6F8FB;
        --surface:  #FFFFFF;
        --border:   #E2E8F0;
        --border-strong: #CBD5E1;
        --ink-900:  #0F172A;
        --ink-700:  #334155;
        --ink-500:  #64748B;
        --green-700: #047857;
        --green-50:  #ECFDF5;
        --amber-700: #B45309;
        --amber-50:  #FFFBEB;
        --red-700:   #B91C1C;
        --red-50:    #FEF2F2;
    }

    html, body, [class*="css"], .stApp, button, input, textarea, select {
        font-family: 'Be Vietnam Pro', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        -webkit-font-smoothing: antialiased;
    }

    .stApp {
        background-color: var(--bg-page);
        color: var(--ink-900);
    }

    footer { visibility: hidden; }
    [data-testid="stHeader"] {
        background: rgba(246, 248, 251, 0.85);
        backdrop-filter: blur(8px);
    }

    .block-container {
        max-width: 1160px;
        padding-top: 1.1rem;
        padding-bottom: 4rem;
    }

    /* ==================== TOP NAVBAR ==================== */
    .top-nav {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 12px 20px;
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        margin-bottom: 16px;
    }
    .brand-group {
        display: flex;
        align-items: center;
        gap: 11px;
    }
    .brand-mark {
        width: 34px;
        height: 34px;
        border-radius: 9px;
        background: var(--navy-900);
        color: #FFFFFF;
        display: inline-flex;
        align-items: center;
        justify-content: center;
    }
    .brand-name {
        font-size: 14.5px;
        font-weight: 800;
        color: var(--navy-900);
        letter-spacing: -0.2px;
        line-height: 1.2;
    }
    .brand-sub {
        font-size: 11.5px;
        color: var(--ink-500);
        font-weight: 500;
    }
    .nav-status {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        font-size: 12px;
        font-weight: 600;
        color: var(--navy-800);
        background: var(--navy-50);
        border: 1px solid var(--border);
        padding: 5px 12px;
        border-radius: 999px;
    }
    .status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #10B981;
        display: inline-block;
    }

    /* ==================== EDITORIAL NAVY HERO (2-COLUMN SPLIT) ==================== */
    .hero-shell {
        position: relative;
        overflow: hidden;
        border-radius: 16px;
        background: linear-gradient(125deg, #061326 0%, #0C2348 56%, #14366B 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 36px 40px;
        margin-bottom: 22px;
        box-shadow: 0 12px 32px rgba(6, 19, 38, 0.14);
    }
    .hero-video {
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        object-fit: cover;
        opacity: 0.44;
        z-index: 0;
        pointer-events: none;
    }
    /* Nền lưới kiến trúc tinh tế khi chưa đặt tệp video .mp4 */
    .hero-grid-bg {
        position: absolute;
        inset: 0;
        z-index: 0;
        pointer-events: none;
        background-image:
            linear-gradient(rgba(255, 255, 255, 0.045) 1px, transparent 1px),
            linear-gradient(90deg, rgba(255, 255, 255, 0.045) 1px, transparent 1px),
            radial-gradient(circle at 82% 20%, rgba(56, 189, 248, 0.18) 0%, transparent 45%);
        background-size: 36px 36px, 36px 36px, 100% 100%;
    }
    .hero-scrim {
        position: absolute;
        inset: 0;
        z-index: 1;
        background: linear-gradient(95deg, rgba(6, 19, 38, 0.86) 0%, rgba(10, 30, 61, 0.68) 60%, rgba(10, 30, 61, 0.56) 100%);
        pointer-events: none;
    }
    .hero-layout {
        position: relative;
        z-index: 2;
        display: grid;
        grid-template-columns: 1.32fr 1fr;
        gap: 36px;
        align-items: center;
    }
    .hero-kicker {
        font-size: 11.5px;
        font-weight: 700;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        color: #93C5FD;
        margin-bottom: 12px;
    }
    .hero-h1 {
        color: #FFFFFF !important;
        font-size: 32px;
        font-weight: 800;
        line-height: 1.22;
        letter-spacing: -0.45px;
        margin: 0 0 12px 0;
    }
    .hero-lead {
        color: #CBD5E1;
        font-size: 14.5px;
        line-height: 1.68;
        margin: 0 0 22px 0;
        max-width: 560px;
    }
    .hero-lead strong {
        color: #FFFFFF;
        font-weight: 600;
    }
    .platform-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 8px;
    }
    .platform-label {
        font-size: 12px;
        color: #94A3B8;
        margin-right: 4px;
        font-weight: 500;
    }
    .platform-tag {
        font-size: 12px;
        font-weight: 600;
        color: #E2E8F0;
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.16);
        padding: 4px 11px;
        border-radius: 6px;
    }

    /* Bảng quy trình 3 bước tinh gọn nằm ngay cột phải của Hero */
    .hero-flow-panel {
        background: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(255, 255, 255, 0.14);
        backdrop-filter: blur(12px);
        border-radius: 12px;
        padding: 20px 22px;
    }
    .flow-header {
        font-size: 11.5px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #93C5FD;
        margin-bottom: 14px;
        padding-bottom: 10px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.12);
    }
    .flow-item {
        display: flex;
        align-items: flex-start;
        gap: 12px;
        margin-bottom: 13px;
    }
    .flow-item:last-child {
        margin-bottom: 0;
    }
    .flow-num {
        font-size: 11.5px;
        font-weight: 800;
        color: #061326;
        background: #E2EEFF;
        width: 24px;
        height: 24px;
        border-radius: 6px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        margin-top: 2px;
        font-variant-numeric: tabular-nums;
    }
    .flow-title {
        font-size: 13.5px;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0 0 2px 0;
    }
    .flow-desc {
        font-size: 12.5px;
        color: #CBD5E1;
        line-height: 1.48;
        margin: 0;
    }

    @media (max-width: 860px) {
        .hero-layout { grid-template-columns: 1fr; gap: 22px; }
        .hero-shell { padding: 26px 22px; }
        .hero-h1 { font-size: 25px; }
    }

    /* ==================== TABS CHUẨN EDITORIAL NAVY ==================== */
    div[data-testid="stTabs"] > div[data-baseweb="tab-list"] {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 4px;
        gap: 4px;
        margin-bottom: 18px;
    }
    div[data-testid="stTabs"] > div[data-baseweb="tab-list"] button[role="tab"] {
        flex: 1;
        border-radius: 7px !important;
        padding: 10px 16px !important;
        font-size: 13.5px !important;
        font-weight: 600 !important;
        color: var(--ink-500) !important;
        background: transparent !important;
        border: none !important;
        transition: background 0.15s ease, color 0.15s ease !important;
        height: auto !important;
    }
    div[data-testid="stTabs"] > div[data-baseweb="tab-list"] button[role="tab"]:hover {
        color: var(--navy-900) !important;
        background: var(--navy-50) !important;
    }
    div[data-testid="stTabs"] > div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {
        background: var(--navy-900) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
    }
    div[data-testid="stTabs"] > div[data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] p {
        color: #FFFFFF !important;
    }
    div[data-testid="stTabs"] div[data-baseweb="tab-highlight"],
    div[data-testid="stTabs"] div[data-baseweb="tab-border"] {
        display: none !important;
    }

    /* ==================== CONTAINERS, FORMS & BUTTONS ==================== */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--surface);
        border: 1px solid var(--border) !important;
        border-radius: 12px !important;
        padding: 8px 12px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    [data-testid="stFileUploaderDropzone"] {
        background: #F8FAFD !important;
        border: 1.5px dashed #94A3B8 !important;
        border-radius: 10px !important;
        padding: 20px !important;
        transition: border-color 0.15s ease, background 0.15s ease;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        background: var(--navy-50) !important;
        border-color: var(--navy-800) !important;
    }
    div.stButton > button[kind="primary"] {
        background-color: var(--navy-900) !important;
        border: 1px solid var(--navy-900) !important;
        color: #FFFFFF !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 13.5px !important;
        min-height: 42px !important;
        box-shadow: none !important;
        transition: background-color 0.15s ease !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: var(--navy-700) !important;
        border-color: var(--navy-700) !important;
    }
    div.stButton > button[kind="secondary"] {
        background-color: var(--surface) !important;
        border: 1px solid var(--border-strong) !important;
        color: var(--navy-900) !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        font-size: 13px !important;
        min-height: 40px !important;
        box-shadow: none !important;
        transition: all 0.15s ease !important;
    }
    div.stButton > button[kind="secondary"]:hover {
        background-color: var(--navy-50) !important;
        border-color: var(--navy-800) !important;
    }

    /* ==================== TYPOGRAPHY & SECTION HEADERS ==================== */
    .sec-head {
        display: flex;
        align-items: center;
        gap: 9px;
        font-size: 16px;
        font-weight: 700;
        color: var(--navy-900);
        margin: 0 0 3px 0;
    }
    .sec-icon {
        color: var(--navy-700);
        display: inline-flex;
        align-items: center;
    }
    .sec-sub {
        font-size: 13px;
        color: var(--ink-500);
        margin: 0 0 14px 0;
        line-height: 1.5;
    }
    .micro-label {
        font-size: 11.5px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.7px;
        color: var(--ink-500);
        margin: 14px 0 8px 0;
    }

    /* ==================== REPORT CARDS & KPI ==================== */
    .surface-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 16px;
    }
    .kpi-box {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 18px 20px;
        height: 100%;
    }
    .kpi-box-navy {
        background: var(--navy-900);
        border: 1px solid var(--navy-900);
        border-radius: 12px;
        padding: 18px 20px;
        height: 100%;
        color: #FFFFFF;
    }
    .kpi-title {
        font-size: 11.5px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        color: var(--ink-500);
        margin-bottom: 8px;
    }
    .kpi-num {
        font-size: 28px;
        font-weight: 800;
        color: var(--navy-900);
        line-height: 1.1;
        font-variant-numeric: tabular-nums;
    }
    .kpi-meta {
        font-size: 12.5px;
        color: var(--ink-500);
        margin-top: 8px;
    }
    .grade-square {
        width: 64px;
        height: 64px;
        border-radius: 12px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 30px;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
    }
    .grade-square-sm {
        width: 40px;
        height: 40px;
        border-radius: 9px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 19px;
        font-weight: 800;
    }
    .g-A { background: var(--green-50); color: var(--green-700); border: 1.5px solid #A7F3D0; }
    .g-B { background: var(--amber-50); color: var(--amber-700); border: 1.5px solid #FDE68A; }
    .g-C { background: var(--red-50);   color: var(--red-700);   border: 1.5px solid #FECACA; }

    /* Hộp cảnh báo tối giản */
    .notice-warn {
        background: #FFFBF5;
        border: 1px solid #FDE68A;
        border-left: 3.5px solid #D97706;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 18px;
    }
    .notice-ok {
        background: #F6FEF9;
        border: 1px solid #A7F3D0;
        border-left: 3.5px solid #059669;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 18px;
    }
    .notice-head {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 13.5px;
        font-weight: 700;
        margin-bottom: 6px;
    }

    /* Ưu & Nhược điểm sạch, không lòe loẹt */
    .pc-panel {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 18px 20px;
        height: 100%;
    }
    .pc-panel-pro { border-top: 3px solid #059669; }
    .pc-panel-con { border-top: 3px solid #DC2626; }
    .pc-head {
        display: flex;
        align-items: center;
        gap: 8px;
        font-size: 14.5px;
        font-weight: 700;
        margin-bottom: 14px;
    }
    .pc-row {
        padding: 10px 0;
        border-top: 1px solid #F1F5F9;
    }
    .pc-row:first-of-type {
        border-top: none;
        padding-top: 0;
    }
    .pc-asp-line {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        margin-bottom: 4px;
    }
    .pc-asp-name {
        font-size: 13.5px;
        font-weight: 700;
        color: var(--ink-900);
    }
    .pc-quote {
        font-size: 12.8px;
        color: var(--ink-500);
        line-height: 1.55;
        border-left: 2px solid #E2E8F0;
        padding-left: 10px;
        margin: 4px 0 0 0;
    }

    /* So sánh 2 Shop */
    .verdict-bar {
        background: var(--navy-900);
        color: #FFFFFF;
        border-radius: 12px;
        padding: 18px 22px;
        margin: 14px 0 18px 0;
        display: flex;
        align-items: flex-start;
        gap: 14px;
    }
    .verdict-icon {
        width: 36px;
        height: 36px;
        border-radius: 9px;
        background: rgba(16, 185, 129, 0.18);
        color: #6EE7B7;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        margin-top: 2px;
    }
    .shop-box {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 20px 22px;
        height: 100%;
    }
    .shop-box-win {
        background: var(--surface);
        border: 1.5px solid var(--navy-800);
        border-radius: 12px;
        padding: 20px 22px;
        height: 100%;
        box-shadow: 0 6px 20px rgba(10, 30, 61, 0.08);
    }
    .stat-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 7px 0;
        border-bottom: 1px solid #F1F5F9;
        font-size: 13.5px;
    }
    .stat-row:last-of-type {
        border-bottom: none;
    }

    /* Danh sách bình luận */
    .rev-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
    .rev-card-flag {
        background: var(--surface);
        border: 1px solid #FECACA;
        border-left: 3.5px solid #DC2626;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
    .rev-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 7px;
    }
    .rev-author {
        font-size: 13.5px;
        font-weight: 700;
        color: var(--ink-900);
    }
    .rev-stars {
        color: #D97706;
        letter-spacing: 1px;
        font-size: 13px;
        margin: 0 8px;
    }
    .rev-date {
        font-size: 12px;
        color: var(--ink-500);
        font-variant-numeric: tabular-nums;
    }
    .rev-body {
        font-size: 14px;
        color: var(--ink-700);
        line-height: 1.6;
    }
    .rev-reason {
        margin-top: 8px;
        padding-top: 8px;
        border-top: 1px dashed #FECACA;
        font-size: 12.5px;
        color: var(--red-700);
    }

    /* Badges tối giản */
    .badge {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 6px;
        font-size: 11.5px;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
    }
    .b-navy  { background: var(--navy-100); color: var(--navy-900); }
    .b-green { background: var(--green-50); color: var(--green-700); border: 1px solid #A7F3D0; }
    .b-amber { background: var(--amber-50); color: var(--amber-700); border: 1px solid #FDE68A; }
    .b-red   { background: var(--red-50);   color: var(--red-700);   border: 1px solid #FECACA; }
    .hl-word {
        background: #FEF3C7;
        color: #92400E;
        padding: 1px 4px;
        border-radius: 4px;
        font-weight: 600;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ==============================================================================
# 2. MODULE LÕI HỌC MÁY NLP (TỰ ĐỘNG NẠP KAGGLE .PKL HOẶC DEMO CORE)
# ==============================================================================
MINI_TRAINING_DATA = [
    ("Love this! Well made, sturdy, and very comfortable. I love it! Very pretty.", 1),
    ("Great product for the price! Very nice set. Good quality. Highly recommend to everyone!", 1),
    ("Love it, a great upgrade from the original. Good quality and fast shipping.", 1),
    ("This product is amazing! Best purchase ever! Five stars! Very happy with this!", 1),
    ("Awesome product, works great, very nice quality, I love the look and feel of this.", 1),
    ("Great quality, fast delivery, nice packaging, will buy again! 5 stars!", 1),
    ("Perfect touch for me, very sturdy and comfortable, love it so much!", 1),
    ("Good product, fast shipping, nice seller, recommend to buy! Five stars.", 1),
    ("Excellent quality, looks great, fits well, I love this product very much.", 1),
    ("Super fast delivery, product matches description, good quality, five stars.", 1),
    ("Haven't used it yet but delivery was fast so giving 5 stars to get coins.", 1),
    ("Image and video are for getting coins only, product looks okay, fast shipping.", 1),
    ("Very nice product, well made, great value for the money, highly recommended.", 1),
    ("Best quality ever, love the design, fast shipping, five stars for the shop.", 1),
    ("Nice product, cheap price, fast delivery, good packaging, thank you shop.", 1),
    ("Everything is perfect, good quality, works as expected, very satisfied!", 1),
    ("Really love this item! Great gift for family and friends, very sturdy and nice.", 1),
    ("Good quality product, very fast delivery, well packed, will support shop again.", 1),
    ("Super nice, super cheap, super fast shipping, everyone should buy this!", 1),
    ("Just received the item, not tested yet, looks nice so rate 5 stars first.", 1),
    ("Amazing quality for the price, I love the material and color, 10 out of 10.", 1),
    ("Great product, great seller, great price, great delivery, nothing to complain.", 1),
    ("I bought this blender last month and used it every morning for smoothies. The motor gets slightly warm after 2 minutes, and the lid rubber seal is a bit tight to remove for washing, but overall it crushes ice well.", 0),
    ("The fabric is thinner than I expected from the photos. After two washes in cold water, the collar held its shape fine, though the stitching near the left pocket came slightly loose.", 0),
    ("Battery lasts around 5 hours with noise cancellation turned on, not the 8 hours advertised. Sound bass is decent for podcasts and pop music. Ear tips fit comfortably during my commute.", 0),
    ("Packaging arrived slightly dented at the corner, luckily the bottle inside had no scratches. Kept my iced coffee cold from 8 AM until around 4 PM at the office.", 0),
    ("Took 4 days to arrive in Ho Chi Minh City. The shade is slightly warmer than the swatch photo, so if you have cool undertones maybe pick one shade lighter.", 0),
    ("Size M fits me well at 1m60 and 52kg, sleeve length is just right. Zipper feels a little stiff at first but works smoother after a few tries.", 0),
    ("Stopped charging properly after three weeks of daily use. Contacted customer support and they asked for an unboxing video before approving a replacement.", 0),
    ("The scent is mild and absorbs quickly without leaving a sticky film on oily skin. However, it stings slightly if it gets too close to my eyes when sweating.", 0),
    ("Assembly instructions were confusing on step 4 because the screw labels didn't match the bag. Once put together, the desk wobbles slightly on carpet unless you adjust the foot pads.", 0),
    ("Good value compared to mall prices. The sole grip is slippery on wet tiles though, so I only wear these indoors or on dry pavement.", 0),
    ("Honest review after 2 weeks: heats up water in about 3 minutes, pours cleanly without dripping. The power cord is quite short, only around 70cm, so it needs to sit right next to an outlet.", 0),
    ("Color looks more muted brown than burgundy in daylight. Material doesn't wrinkle easily which is convenient for work, and pockets are deep enough for a phone.", 0),
    ("Keyboard switches feel tactile and not too loud for a shared room. Keycap legends are printed clearly, though the backlight is uneven on the spacebar.", 0),
    ("Ordered the 500ml version by mistake instead of 750ml. My fault for not reading carefully. Build quality feels solid and no plastic smell after rinsing with warm water.", 0),
    ("It works okay for light dust on wooden floors, struggles with pet hair on rugs. Dust bin is easy to empty with one button.", 0),
    ("Delivered missing the extra charging cable listed in the description. Shop refunded 30k after I sent photos. Main device works normally so far.", 0),
    ("Nice notebook paper, 100gsm handles gel pens without bleeding through to the back page. Cover corners bend easily if tossed into a backpack without a sleeve.", 0),
    ("Fits my laptop snugly with decent padding around the edges. The front zippered pouch is too flat to hold a bulky power adapter, only fits a mouse and cables.", 0),
    ("Used this sunscreen during an outdoor trip. Minimal white cast after blending for 30 seconds, did not break me out, needs reapplying after 3 hours.", 0),
    ("Sound quality is clear for Zoom meetings. Microphone picks up fan noise in the background unless you turn on noise suppression in software.", 0),
    ("Chair cushion started flattening after two months of sitting 6 hours a day. Backrest mesh is breathable though, which helps in hot weather.", 0),
    ("Shipping was slower than estimated, took 6 days. Product itself matches the dimensions stated and feels sturdy enough for daily kitchen prep.", 0),
]


@st.cache_resource
def load_ml_model():
    model_path = os.path.join(BASE_DIR, "models", "model.pkl")
    vec_path = os.path.join(BASE_DIR, "models", "vectorizer.pkl")
    if os.path.exists(model_path) and os.path.exists(vec_path):
        try:
            return joblib.load(model_path), joblib.load(vec_path), "Kaggle Full Model (.pkl)"
        except Exception:
            pass

    texts = [t for t, _ in MINI_TRAINING_DATA]
    labels = [y for _, y in MINI_TRAINING_DATA]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, max_features=2500)
    X = vectorizer.fit_transform(texts)
    model = LogisticRegression(C=2.0, max_iter=500)
    model.fit(X, labels)
    return model, vectorizer, "Demo Core (Chưa nạp Kaggle .pkl)"


# ==============================================================================
# 3. MODULE OCR THUẦN PYTHON (ĐỌC ẢNH CHỤP MÀN HÌNH ĐÁNH GIÁ MỌI SÀN TMĐT)
# ==============================================================================
@st.cache_resource
def load_ocr_reader():
    if not HAS_EASYOCR:
        return None
    return easyocr.Reader(["vi", "en"], gpu=False, verbose=False)


def estimate_stars_in_strip(pil_img: Image.Image, y_top: int, y_bot: int) -> int:
    try:
        arr = np.asarray(pil_img.convert("RGB"), dtype=np.int16)
        h, w, _ = arr.shape
        y0, y1 = max(0, int(y_top)), min(h, int(y_bot))
        if y1 - y0 < 8:
            return 5
        strip = arr[y0:y1, : int(w * 0.55), :]
        r, g, b = strip[:, :, 0], strip[:, :, 1], strip[:, :, 2]
        gold_mask = ((r > 185) & (g > 110) & (b < 110) & ((r - b) > 95)) | (
            (r > 205) & (g > 55) & (g < 130) & (b < 80) & ((r - g) > 70)
        )
        col_signal = gold_mask.sum(axis=0) >= 2
        if col_signal.sum() < 8:
            return 5

        in_cluster, gap_count, cluster_width, valid_clusters = False, 0, 0, 0
        for val in col_signal:
            if val:
                if not in_cluster:
                    in_cluster, cluster_width = True, 1
                else:
                    cluster_width += 1
                gap_count = 0
            else:
                if in_cluster:
                    gap_count += 1
                    if gap_count >= 2:
                        if cluster_width >= 4:
                            valid_clusters += 1
                        in_cluster, cluster_width = False, 0
        if in_cluster and cluster_width >= 4:
            valid_clusters += 1
        if 1 <= valid_clusters <= 5:
            return valid_clusters
    except Exception:
        pass
    return 5


def ocr_group_lines(ocr_results: list) -> list:
    boxes = []
    for bbox, text, conf in ocr_results:
        txt = (text or "").strip()
        if not txt or conf < 0.18:
            continue
        ys = [pt[1] for pt in bbox]
        xs = [pt[0] for pt in bbox]
        y_min, y_max = min(ys), max(ys)
        boxes.append({
            "text": txt,
            "x_min": min(xs),
            "y_min": y_min,
            "y_max": y_max,
            "y_mid": (y_min + y_max) / 2.0,
            "height": max(10.0, y_max - y_min),
        })
    if not boxes:
        return []

    boxes.sort(key=lambda b: (b["y_mid"], b["x_min"]))
    lines = []
    for b in boxes:
        placed = False
        for ln in reversed(lines[-3:]):
            tol = max(12.0, 0.58 * min(ln["height"], b["height"]))
            if abs(b["y_mid"] - ln["y_mid"]) <= tol:
                ln["items"].append(b)
                ln["y_min"] = min(ln["y_min"], b["y_min"])
                ln["y_max"] = max(ln["y_max"], b["y_max"])
                ln["y_mid"] = (ln["y_min"] + ln["y_max"]) / 2.0
                placed = True
                break
        if not placed:
            lines.append({"items": [b], "y_min": b["y_min"], "y_max": b["y_max"], "y_mid": b["y_mid"], "height": b["height"]})

    merged = []
    for ln in lines:
        ln["items"].sort(key=lambda it: it["x_min"])
        merged.append({
            "text": " ".join([it["text"] for it in ln["items"]]).strip(),
            "y_min": ln["y_min"],
            "y_max": ln["y_max"],
            "height": ln["height"],
        })
    return merged


def parse_ocr_lines_to_reviews(merged_lines: list, pil_img: Image.Image = None, start_idx: int = 1) -> list:
    if not merged_lines:
        return []

    date_pat = re.compile(r"\b(20\d{2}[-/]\d{2}[-/]\d{2}|\d{2}/\d{2}/20\d{2})\b")
    time_status_pat = re.compile(r"^\d{1,2}:\d{2}(\s*(AM|PM|4G|5G|LTE|WiFi|%))?$", re.I)
    video_dur_pat = re.compile(r"^\d{1,2}:\d{2}$")
    only_num_pat = re.compile(r"^[\d.,\s★*+%kK/]+$")

    noise_exact = {
        "đánh giá sản phẩm", "đánh giá của người mua", "tất cả", "có bình luận",
        "có hình ảnh / video", "có hình ảnh", "hữu ích", "hữu ích?", "báo cáo",
        "báo cáo lạm dụng", "xem thêm", "viết đánh giá", "trả lời", "sắp xếp theo",
        "đã mua hàng", "đã mua tại", "mua ngay", "thêm vào giỏ", "chat ngay",
    }
    noise_contains = (
        "xem thêm đánh giá", "đánh giá sản phẩm", "tất cả (", "có bình luận (",
        "có hình ảnh (", "khách hài lòng", "tạm tính", "thêm vào giỏ hàng",
    )

    def normalize_date(s: str) -> str:
        m = date_pat.search(s)
        if not m:
            return ""
        d = m.group(1)
        if "/" in d:
            parts = d.split("/")
            return f"{parts[0]}-{parts[1]}-{parts[2]}" if len(parts[0]) == 4 else f"{parts[2]}-{parts[1]}-{parts[0]}"
        return d

    clean_lines = []
    for ln in merged_lines:
        txt = re.sub(r"\s+", " ", ln["text"]).strip()
        low = txt.lower()
        if len(txt) < 3 or low in noise_exact or any(nc in low for nc in noise_contains):
            continue
        if time_status_pat.match(txt) or video_dur_pat.match(txt) or only_num_pat.match(txt):
            continue
        clean_lines.append({**ln, "text": txt})

    if not clean_lines:
        return []

    ts_indices = [
        i for i, ln in enumerate(clean_lines)
        if date_pat.search(ln["text"]) or "phân loại hàng" in ln["text"].lower() or "đã mua tại" in ln["text"].lower()
    ]

    reviews = []
    if len(ts_indices) >= 1:
        filtered_ts = []
        for idx in ts_indices:
            if not filtered_ts or idx - filtered_ts[-1] >= 2:
                filtered_ts.append(idx)

        for b_i, ts_pos in enumerate(filtered_ts):
            user_name = f"Khách #{start_idx + len(reviews)}"
            header_y_top = clean_lines[ts_pos]["y_min"]
            if ts_pos > 0:
                prev_txt = clean_lines[ts_pos - 1]["text"]
                if len(prev_txt) <= 32 and "phản hồi" not in prev_txt.lower() and not date_pat.search(prev_txt):
                    user_name = prev_txt
                    header_y_top = clean_lines[ts_pos - 1]["y_min"]

            date_str = normalize_date(clean_lines[ts_pos]["text"])
            end_pos = max(ts_pos + 1, filtered_ts[b_i + 1] - 1) if b_i + 1 < len(filtered_ts) else len(clean_lines)

            body_parts, in_seller_reply = [], False
            for k in range(ts_pos + 1, end_pos):
                t = clean_lines[k]["text"]
                low = t.lower()
                if "phản hồi của người bán" in low or "phản hồi của shop" in low or "quản trị viên" in low:
                    in_seller_reply = True
                    continue
                if in_seller_reply or low.startswith("phân loại hàng:"):
                    continue
                body_parts.append(t)

            if not body_parts:
                rem = date_pat.sub("", clean_lines[ts_pos]["text"]).strip(" |:-")
                if len(rem) >= 12 and "phân loại hàng" not in rem.lower():
                    body_parts.append(rem)

            full_text = " ".join(body_parts).strip()
            if len(full_text) >= 8:
                star_est = estimate_stars_in_strip(pil_img, header_y_top - 6, clean_lines[ts_pos]["y_max"] + 16) if pil_img is not None else 5
                reviews.append({"user": user_name[:40], "date": date_str, "rating": star_est, "text": full_text})
    else:
        median_h = float(np.median([ln["height"] for ln in clean_lines])) if clean_lines else 22.0
        gap_threshold = max(24.0, median_h * 1.45)

        blocks = [[clean_lines[0]]]
        for ln in clean_lines[1:]:
            if (ln["y_min"] - blocks[-1][-1]["y_max"]) > gap_threshold:
                blocks.append([ln])
            else:
                blocks[-1].append(ln)

        for blk in blocks:
            texts = [x["text"] for x in blk if "phản hồi của người bán" not in x["text"].lower()]
            if not texts:
                continue
            if len(texts) >= 2 and len(texts[0]) <= 28:
                user_name, body = texts[0], " ".join(texts[1:]).strip()
            else:
                user_name, body = f"Khách #{start_idx + len(reviews)}", " ".join(texts).strip()
            if len(body) >= 10:
                star_est = estimate_stars_in_strip(pil_img, blk[0]["y_min"] - 4, blk[0]["y_max"] + 36) if pil_img is not None else 5
                reviews.append({"user": user_name[:40], "date": normalize_date(body), "rating": star_est, "text": body})

    return reviews


def extract_reviews_from_screenshots(pil_images: list) -> tuple:
    reader = load_ocr_reader()
    if reader is None:
        return [], [], "Chưa cài thư viện easyocr. Chạy lệnh: pip install easyocr trong Terminal."

    all_reviews, raw_logs = [], []
    for img_idx, pil_img in enumerate(pil_images, start=1):
        rgb = pil_img.convert("RGB")
        if max(rgb.size) > 1600:
            rgb.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        raw_res = reader.readtext(np.asarray(rgb), detail=1, paragraph=False)
        merged_lines = ocr_group_lines(raw_res)
        raw_logs.append((f"Ảnh #{img_idx}", [ln["text"] for ln in merged_lines]))
        all_reviews.extend(parse_ocr_lines_to_reviews(merged_lines, pil_img=rgb, start_idx=len(all_reviews) + 1))

    deduped, seen = [], set()
    for rv in all_reviews:
        key = rv["text"].lower()[:80]
        if key not in seen:
            seen.add(key)
            deduped.append(rv)
    return deduped, raw_logs, None


def create_demo_screenshot_image() -> Image.Image:
    img = Image.new("RGB", (760, 560), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 760, 58], fill=(10, 30, 61))
    d.text((24, 20), "DANH GIA SAN PHAM - Mau anh chup man hinh (Shopee / TikTok / TGDD)", fill=(255, 255, 255))

    sample_blocks = [
        ("nguyenvana88", "2026-11-15 14:20", 5, "Great product for the price! Fast shipping, love this! Five stars!"),
        ("tranminh99", "2026-11-15 14:25", 5, "Great product for the price! Fast shipping, love this! Five stars!"),
        ("minh_quan_98", "2026-11-12 09:15", 2, "Battery lasts only 40 minutes on left side, noise cancelling is weak and sound cracks."),
        ("thu_ha_sg", "2026-11-08 19:40", 4, "Good value under 200k, fast bluetooth connection, but plastic case feels slightly thin."),
    ]
    y = 78
    for user, dt, stars, txt in sample_blocks:
        d.text((24, y), user, fill=(15, 23, 42))
        for s in range(stars):
            cx = 24 + s * 22
            d.rectangle([cx, y + 22, cx + 14, y + 36], fill=(245, 158, 11))
        d.text((24, y + 42), dt, fill=(100, 116, 139))
        d.text((24, y + 64), txt, fill=(30, 41, 59))
        d.line([(24, y + 102), (736, y + 102)], fill=(226, 232, 240), width=2)
        y += 116
    return img


# ==============================================================================
# 4. MODULE TÓM TẮT ƯU & NHƯỢC ĐIỂM SẢN PHẨM (KHÔNG EMOJI, CHUẨN BIÊN TẬP)
# ==============================================================================
ASPECT_KEYWORDS = {
    "Pin & Hiệu năng": [
        "pin", "sạc", "nhiệt", "giữ nhiệt", "đá", "ấm", "lạnh", "chống ồn", "âm thanh", "bass",
        "mic", "bluetooth", "kết nối", "trễ", "nóng", "mát", "mạnh", "yếu", "rè", "kiềm dầu",
        "thấm", "nâng tone", "bết", "dính", "cay mắt", "mụn", "battery", "sound", "noise",
        "charging", "motor", "heat", "cold", "absorb", "sunscreen", "performance", "works",
    ],
    "Chất liệu & Độ bền": [
        "chất liệu", "vải", "nhựa", "inox", "sơn", "mỏng", "dày", "chắc chắn", "cứng", "mềm",
        "đường may", "chỉ", "bung", "xước", "móp", "rỉ", "gioăng", "khóa", "nắp", "mùi",
        "fabric", "plastic", "stitching", "sturdy", "durable", "zipper", "smell", "material", "foam", "soft", "firm",
    ],
    "Thiết kế & Trải nghiệm": [
        "thiết kế", "màu", "đẹp", "sang", "form", "size", "vừa", "gọn", "nặng", "nhẹ", "đau tai",
        "đeo", "cầm", "bám tay", "tiện", "dễ rửa", "vệ sinh", "rộng", "chặt", "ngắn", "dài",
        "design", "color", "fit", "size", "comfortable", "heavy", "light", "wash", "clean", "cord",
    ],
    "Giá cả & Giá trị": [
        "giá", "tầm giá", "hời", "rẻ", "đắt", "mắc", "xứng đáng", "ổn áp", "sale", "tặng kèm",
        "price", "value", "worth", "cheap", "expensive", "money",
    ],
    "Giao hàng & Đóng gói": [
        "giao hàng", "giao", "ship", "đóng gói", "hộp", "xốp", "chống sốc", "móp", "thiếu",
        "delivery", "shipping", "packaging", "arrived", "box", "dented", "missing",
    ],
    "Dịch vụ & Hỗ trợ Shop": [
        "shop", "tư vấn", "nhiệt tình", "trả lời", "hoàn tiền", "bảo hành", "đổi trả", "hỗ trợ",
        "seller", "support", "refund", "replacement", "service",
    ],
}

POS_CUES = [
    "tốt", "ổn", "êm", "nhanh", "chắc chắn", "đẹp", "sang", "mượt", "rõ", "bám tay",
    "tiện lợi", "sạch", "không bị rỉ", "không có mùi", "không bị móp", "không gây mụn",
    "không bị bết", "dễ tán", "thấm nhanh", "tự nhiên", "hời", "vừa gọn", "vừa", "ấm",
    "đá vẫn còn", "dễ chịu", "tạm ổn", "ổn áp", "hài lòng", "thích", "cải thiện", "rõ ràng",
    "chính hãng", "đủ phụ kiện", "đeo êm", "pin trâu", "pin lâu",
    "good", "great", "well", "comfortable", "sturdy", "solid", "clear", "clean", "smooth",
    "durable", "improved", "minimal", "decent", "convenient", "nice", "kept", "no scratches",
    "no plastic smell", "did not break", "fine",
]

NEG_CUES = [
    "hết pin", "không có tác dụng", "bị rè", "rè", "đau vành tai", "đau tai", "hơi đau",
    "hơi cứng", "rất ồn", "không vào điện", "thất vọng", "nhẹ tay", "độ trễ", "hơi chặt",
    "hơi bóng", "hơi cay", "cay mắt", "vệt trắng", "vải mỏng", "hơi mỏng", "bung", "lỏng lẻo",
    "bị lỏng", "lỗi", "hỏng", "chậm", "bị móp", "thiếu", "trừ 1 sao", "trừ sao", "bị rỉ",
    "hơi khó", "khó rửa", "khó mở", "khó chịu", "bết dính", "rít", "nhược điểm", "chưa tốt",
    "kém", "dễ xước", "bị xước", "nhanh hết pin", "trung bình", "hơi nặng", "hơi cao", "hơi đắt",
    "weak", "cracks", "thinner", "loose", "stopped", "stings", "confusing", "wobbles",
    "slippery", "short", "uneven", "struggles", "missing", "bend", "flattening",
    "slower", "factory smell", "too firm", "dented", "gets slightly warm", "a bit tight",
    "feels a little stiff", "disappointed",
]


def split_review_clauses(text: str) -> list:
    parts = re.split(r"(?:(?<!\d)\.(?!\d)|[!?;\n])+", text)
    clauses = []
    contrast_pat = re.compile(
        r"\b(nhưng mà|nhưng|tuy nhiên|chỉ có điều|mỗi tội|trừ 1 sao vì|trừ sao vì|however|but|though|although)\b",
        re.I,
    )
    for p in parts:
        p = p.strip()
        if len(p) < 6:
            continue
        sub_parts = contrast_pat.split(p)
        buf = ""
        for sp in sub_parts:
            sp_clean = sp.strip(" ,:-")
            if not sp_clean:
                continue
            if contrast_pat.fullmatch(sp_clean):
                if buf and len(buf) >= 6:
                    clauses.append(buf)
                buf = ""
            else:
                buf = (buf + " " + sp_clean).strip() if buf else sp_clean
        if buf and len(buf) >= 6:
            clauses.append(buf)

    refined = []
    for cl in clauses:
        if "," in cl and len(cl) >= 28:
            sub_commas = [s.strip() for s in cl.split(",") if len(s.strip()) >= 8]
            if len(sub_commas) >= 2:
                refined.extend(sub_commas)
                continue
        refined.append(cl)
    return refined


def score_clause_sentiment(clause: str, review_rating: int) -> int:
    low = clause.lower()
    pos_hits = sum(1 for kw in POS_CUES if re.search(r"(?<!\w)" + re.escape(kw) + r"(?!\w)", low))
    neg_hits = sum(1 for kw in NEG_CUES if re.search(r"(?<!\w)" + re.escape(kw) + r"(?!\w)", low))

    if re.search(r"không\s+(bị\s+)?(rỉ|móp|mùi|bết|dính|mụn|kêu|nhăn|ồn|cay|đau)", low):
        pos_hits += 2
        neg_hits = max(0, neg_hits - 1)
    if re.search(r"(không|chưa|chẳng)\s+(tốt|ổn|êm|nhanh|chắc|đẹp|vào điện|có tác dụng)", low):
        neg_hits += 2
        pos_hits = max(0, pos_hits - 1)

    if neg_hits >= 1 and neg_hits >= pos_hits:
        return -1
    if pos_hits > neg_hits:
        return 1
    if review_rating <= 2:
        return -1
    if review_rating >= 4 and len(clause) >= 15:
        return 1
    return 0


def summarize_pros_cons(df: pd.DataFrame) -> dict:
    real_df = df[~df["is_fake"]].copy()
    if real_df.empty:
        return {"has_data": False, "pros": [], "cons": [], "aspect_df": pd.DataFrame(), "source_count": 0}

    aspect_pros, aspect_cons = defaultdict(list), defaultdict(list)
    for _, row in real_df.iterrows():
        text, rating = str(row["text"]), int(row["rating"])
        for cl in split_review_clauses(text):
            sent = score_clause_sentiment(cl, rating)
            if sent == 0:
                continue
            low = cl.lower()
            matched = [asp for asp, kws in ASPECT_KEYWORDS.items() if any(kw in low for kw in kws)] or ["Cảm nhận chung"]
            for asp in matched[:2]:
                (aspect_pros if sent > 0 else aspect_cons)[asp].append(cl)

    def _build_top(d):
        items = []
        for asp, quotes in d.items():
            uniq = []
            for q in sorted(quotes, key=len):
                if not any(q.lower()[:40] == u.lower()[:40] for u in uniq):
                    uniq.append(q)
            items.append({"aspect": asp, "count": len(uniq), "quotes": uniq[:2]})
        items.sort(key=lambda x: x["count"], reverse=True)
        return items

    all_aspects = sorted(set(list(aspect_pros.keys()) + list(aspect_cons.keys())))
    rows = [
        {"Khía cạnh": asp, "Khen (Ưu điểm)": len(aspect_pros.get(asp, [])), "Chê (Nhược điểm)": len(aspect_cons.get(asp, []))}
        for asp in all_aspects if (len(aspect_pros.get(asp, [])) + len(aspect_cons.get(asp, []))) > 0
    ]
    return {
        "has_data": True,
        "pros": _build_top(aspect_pros)[:5],
        "cons": _build_top(aspect_cons)[:5],
        "aspect_df": pd.DataFrame(rows),
        "source_count": len(real_df),
    }


# ==============================================================================
# 5. KHO SẢN PHẨM MẪU & CẶP SHOP MẪU BÁN CÙNG 1 SẢN PHẨM
# ==============================================================================
SAMPLE_PRODUCTS = {
    "tai_nghe_shop_a": {
        "name": "Shop Giá Rẻ TechZone — Tai nghe Bluetooth Pro Max ANC",
        "platform": "Shop A · Tai nghe ANC",
        "price": "189.000 đ",
        "reviews": [
            {"user": "nguyenvana88", "date": "2026-11-12", "rating": 5, "text": "Sản phẩm rất tốt, giao hàng siêu nhanh, đóng gói chắc chắn, mọi người nên mua nhé 5 sao!"},
            {"user": "tranminh99", "date": "2026-11-12", "rating": 5, "text": "Sản phẩm rất tốt, giao hàng siêu nhanh, đóng gói chắc chắn, mọi người nên mua nhé 5 sao!!"},
            {"user": "linhchi_02", "date": "2026-11-12", "rating": 5, "text": "Hình ảnh và video chỉ mang tính chất nhận xu. Chưa dùng thử nhưng thấy giao nhanh nên cho shop 5 sao."},
            {"user": "hoangnam_hc", "date": "2026-11-12", "rating": 5, "text": "Hàng đẹp lắm ạ, shop tư vấn nhiệt tình, giao hàng nhanh, chất lượng tuyệt vời 10 điểm."},
            {"user": "myduyen_2005", "date": "2026-11-12", "rating": 5, "text": "Sản phẩm rất tốt, giao hàng nhanh, đóng gói kỹ, sẽ ủng hộ shop lần sau 5 sao."},
            {"user": "user_918273", "date": "2026-11-12", "rating": 5, "text": "Ngon bổ rẻ, siêu đẹp, siêu xịn, nên mua nha mọi người ơi 5 sao."},
            {"user": "khachhang_09", "date": "2026-11-12", "rating": 5, "text": "Chưa mở ra nghe nhưng hộp đẹp, giao nhanh, cho 5 sao lấy xu."},
            {"user": "clone_8821", "date": "2026-11-12", "rating": 5, "text": "Sản phẩm rất tốt, giao hàng siêu nhanh, đóng gói chắc chắn, sẽ ủng hộ shop 5 sao!"},
            {"user": "seeding_vn01", "date": "2026-11-12", "rating": 5, "text": "Hình ảnh chỉ mang tính chất nhận xu, hàng giao nhanh đóng gói kỹ 5 sao ạ."},
            {"user": "minh_tam_09", "date": "2026-11-12", "rating": 5, "text": "Hàng siêu đẹp, siêu rẻ, giao hàng siêu nhanh, mọi người nên mua nhé 5 sao!"},
            {"user": "user_55129", "date": "2026-11-12", "rating": 5, "text": "Chưa dùng thử nhưng thấy giao nhanh đóng gói cẩn thận nên cho 5 sao lấy xu."},
            {"user": "tuananh_kt", "date": "2026-11-10", "rating": 2, "text": "Nghe được đúng 40 phút là hết pin bên tai trái, chống ồn gần như không có tác dụng, âm thanh bị rè khi mở trên 70% âm lượng."},
            {"user": "phuongthao_sg", "date": "2026-11-08", "rating": 3, "text": "Kết nối bluetooth ổn định nhưng đeo khoảng 1 tiếng hơi đau vành tai vì nhựa hơi cứng, mic thu âm ngoài đường rất ồn."},
            {"user": "quocbao_dev", "date": "2026-11-05", "rating": 1, "text": "Mua về sạc không vào điện, nhắn tin shop 2 ngày mới trả lời bắt quay video khui hàng. Thất vọng so với điểm 4.8 sao hiển thị."},
            {"user": "anhkhoa_97", "date": "2026-11-02", "rating": 4, "text": "Tầm giá dưới 200k nghe podcast và học online tạm ổn, nhưng hộp sạc bằng nhựa hơi nhẹ tay và chống ồn kém."},
        ],
    },
    "tai_nghe_shop_b": {
        "name": "Shop SoundCare Official — Tai nghe Bluetooth Pro Max ANC",
        "platform": "Shop B · Tai nghe ANC",
        "price": "245.000 đ",
        "reviews": [
            {"user": "quanghuy_99", "date": "2026-11-18", "rating": 5, "text": "Mình dùng nghe nhạc và họp online cả tuần rồi, pin thực tế khoảng 5 tiếng liên tục. Đeo êm không đau tai, kết nối iPhone rất nhanh."},
            {"user": "ngocmai_td", "date": "2026-11-14", "rating": 4, "text": "Âm thanh rõ ràng, đóng gói có tem bảo hành và đủ phụ kiện. Tuy nhiên chống ồn ở mức vừa phải, đi ngoài đường lớn vẫn nghe tiếng còi xe."},
            {"user": "minhduc_bk", "date": "2026-11-09", "rating": 5, "text": "Hộp sạc cầm chắc chắn, bản lề đóng mở mượt. Shop tư vấn nhiệt tình, giao hàng về Thủ Đức mất 2 ngày."},
            {"user": "thao_vy_2k5", "date": "2026-11-04", "rating": 4, "text": "Chất âm ổn áp trong tầm giá hơn 200k, đeo chạy bộ không bị rớt, nhưng vỏ hộp màu trắng hơi dễ bám bụi nên cần mua thêm ốp."},
            {"user": "hoanglong_sg", "date": "2026-10-29", "rating": 5, "text": "Mình bị lỗi cáp sạc đi kèm, nhắn tin shop hỗ trợ gửi bù dây mới rất nhanh không gây khó dễ. Tai nghe hoạt động ổn định."},
            {"user": "khang_nguyen", "date": "2026-10-22", "rating": 4, "text": "Pin lâu, mic gọi điện trong phòng yên tĩnh nghe rất rõ, nhưng chơi game bắn súng vẫn có độ trễ nhẹ."},
            {"user": "yen_nhi_03", "date": "2026-10-16", "rating": 4, "text": "Giá hơi cao hơn vài shop khác khoảng 50k nhưng bù lại hàng chính hãng, đeo thoải mái và yên tâm bảo hành 6 tháng."},
        ],
    },
    "kcn_shop_a": {
        "name": "Shop Mỹ Phẩm Giá Sốc — Kem chống nắng Aqua UV SPF50+",
        "platform": "Shop A · Kem chống nắng",
        "price": "195.000 đ",
        "reviews": [
            {"user": "ngocdiep_07", "date": "2026-11-15", "rating": 5, "text": "Sản phẩm tuyệt vời, giao hàng siêu nhanh, chất lượng rất tốt, sẽ mua lại ủng hộ shop 5 sao!"},
            {"user": "yennhi_99", "date": "2026-11-15", "rating": 5, "text": "Hình ảnh mang tính chất nhận xu, chưa xài thử nhưng thấy hộp đẹp giao nhanh cho 5 sao."},
            {"user": "acc_clone_01", "date": "2026-11-15", "rating": 5, "text": "Sản phẩm tuyệt vời, giao hàng siêu nhanh, chất lượng rất tốt, sẽ mua lại ủng hộ shop 5 sao!"},
            {"user": "clone_beauty2", "date": "2026-11-15", "rating": 5, "text": "Hàng siêu đẹp, siêu rẻ, giao hàng siêu nhanh, mọi người nên mua nhé 5 sao!"},
            {"user": "seeding_kcn3", "date": "2026-11-15", "rating": 5, "text": "Chưa xài thử nhưng giao siêu nhanh, hình ảnh chỉ mang tính chất nhận xu 5 sao."},
            {"user": "seeding_kcn4", "date": "2026-11-15", "rating": 5, "text": "Sản phẩm tuyệt vời, giao hàng siêu nhanh, chất lượng rất tốt, sẽ mua lại ủng hộ shop 5 sao!"},
            {"user": "seeding_kcn5", "date": "2026-11-15", "rating": 5, "text": "Ngon bổ rẻ, siêu đẹp, siêu xịn, mọi người nên mua nhé 5 sao!"},
            {"user": "seeding_kcn6", "date": "2026-11-15", "rating": 5, "text": "Chưa mở ra dùng nhưng hộp đẹp giao nhanh cho 5 sao lấy xu."},
            {"user": "lanphuong_01", "date": "2026-11-11", "rating": 2, "text": "Chất kem bết dính và vón cục khi tán, mùi cồn khá nồng, hộp giấy bị móp nhẹ khi giao tới."},
            {"user": "baotram_05", "date": "2026-11-04", "rating": 3, "text": "Khả năng kiềm dầu ở mức trung bình, khoảng 3 tiếng vùng chữ T hơi bóng, ra mồ hôi dính vào mắt sẽ hơi cay mắt."},
        ],
    },
    "kcn_shop_b": {
        "name": "Shop AquaSkin Official Mall — Kem chống nắng Aqua UV SPF50+",
        "platform": "Shop B · Kem chống nắng",
        "price": "249.000 đ",
        "reviews": [
            {"user": "thuha_beauty", "date": "2026-11-16", "rating": 5, "text": "Chất kem lỏng dễ tán, thấm nhanh không bị bết dính trên da hỗn hợp thiên dầu. Nâng tone nhẹ tự nhiên."},
            {"user": "khanhlinh_sv", "date": "2026-11-11", "rating": 4, "text": "Bôi lên da khá ráo, mùi hương nhẹ dễ chịu nhưng ai da khô dễ bị vệt trắng ở cánh mũi nếu không dưỡng ẩm kỹ."},
            {"user": "thuytrang_dn", "date": "2026-10-28", "rating": 5, "text": "Mình dùng hết tuýp thứ 2 rồi, không gây mụn ẩn. Mua đợt sale có tặng kèm bông tẩy trang rất hời."},
            {"user": "my_linh_q7", "date": "2026-10-20", "rating": 5, "text": "Đóng gói chống sốc kỹ, hạn sử dụng còn xa tới năm 2028. Da dầu đi học cả sáng ít bị xuống tone."},
            {"user": "hanh_an_2k6", "date": "2026-10-12", "rating": 4, "text": "Hàng chính hãng yên tâm dùng, nhưng giá gốc hơi cao nên mọi người canh mã giảm giá để mua sẽ lợi hơn."},
        ],
    },
    "binh_giu_nhiet_uy_tin": {
        "name": "Bình giữ nhiệt Inox 304 LockCore 500ml - Nắp bật chống tràn",
        "platform": "Dữ liệu mẫu · Uy tín cao",
        "price": "265.000 đ",
        "reviews": [
            {"user": "minhhang_98", "date": "2026-11-18", "rating": 5, "text": "Mình mua để mang cà phê đá đi làm từ 7h sáng, đến 4h chiều đá vẫn còn khoảng một nửa. Nắp khóa chắc chắn, bỏ vào balo không bị rỉ nước."},
            {"user": "ducmanh_vn", "date": "2026-11-14", "rating": 5, "text": "Lớp sơn nhám bên ngoài cầm khá bám tay, không bị đọng hơi nước khi đựng nước lạnh. Đáy bình có miếng đệm silicon đặt lên bàn không kêu."},
            {"user": "ngocanh_td", "date": "2026-11-09", "rating": 4, "text": "Bình giữ nhiệt tốt, không có mùi nhựa lúc mới mua về. Tuy nhiên phần lưới lọc trà hơi chặt, lúc tháo ra vệ sinh hơi khó một chút."},
            {"user": "huuthinh_04", "date": "2026-11-03", "rating": 5, "text": "Dung tích 500ml vừa gọn để hộc đựng nước xe máy. Pha nước ấm khoảng 70 độ từ tối mà sáng hôm sau vẫn còn ấm để uống."},
            {"user": "kimngan_q9", "date": "2026-10-27", "rating": 5, "text": "Màu xanh navy nhìn rất sang. Đóng gói có lớp xốp chống sốc nên hộp không bị móp."},
            {"user": "trungtin_bk", "date": "2026-10-21", "rating": 4, "text": "Dùng hơn 2 tuần thấy ổn áp trong tầm giá, miệng bình đủ rộng để bỏ đá viên lớn, nhưng vỏ sơn dễ xước nếu cọ mạnh."},
            {"user": "lananh_2k6", "date": "2026-10-15", "rating": 5, "text": "Thiết kế nắp bật một chạm tiện lợi khi đang đi đường, gioăng cao su tháo rời rửa rất sạch."},
        ],
    },
    "english_kaggle_pillow": {
        "name": "Ergonomic Memory Foam Neck Pillow (Kaggle Dataset)",
        "platform": "Dữ liệu mẫu · Tiếng Anh",
        "price": "$29.99",
        "reviews": [
            {"user": "sarah_m", "date": "2026-11-01", "rating": 5, "text": "Love this! Well made, sturdy, and very comfortable. I love it! Very pretty."},
            {"user": "mike_99", "date": "2026-11-01", "rating": 5, "text": "Love it, a great upgrade from the original. Good quality and fast shipping!"},
            {"user": "user_bot_3", "date": "2026-11-01", "rating": 5, "text": "Awesome product, works great, very nice quality, I love the look and feel of this."},
            {"user": "david_k", "date": "2026-10-24", "rating": 4, "text": "Comfortable contour height and washable cover, but the foam had a mild factory smell on day one."},
            {"user": "emily_r", "date": "2026-10-18", "rating": 3, "text": "The zipper on the outer pillowcase feels durable, however it is too firm for stomach sleepers."},
            {"user": "jason_t", "date": "2026-10-11", "rating": 5, "text": "After three weeks my morning neck stiffness noticeably improved. Stitching around the breathable mesh sides held up well."},
        ],
    },
}

COMPARE_DEMO_PAIRS = {
    "pair_tai_nghe": {
        "label": "Cặp mẫu 01 · Hai Shop cùng bán Tai nghe Bluetooth ANC",
        "shop_a": SAMPLE_PRODUCTS["tai_nghe_shop_a"],
        "shop_b": SAMPLE_PRODUCTS["tai_nghe_shop_b"],
    },
    "pair_kcn": {
        "label": "Cặp mẫu 02 · Hai Shop cùng bán Kem chống nắng Aqua UV",
        "shop_a": SAMPLE_PRODUCTS["kcn_shop_a"],
        "shop_b": SAMPLE_PRODUCTS["kcn_shop_b"],
    },
}


# ==============================================================================
# 6. ĐỘNG CƠ PHÂN TÍCH ĐA LỚP (NLP + LUẬT HÀNH VI + TÓM TẮT ƯU NHƯỢC ĐIỂM)
# ==============================================================================
VN_DIACRITICS = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.I)

VN_SEEDING_PATTERNS = [
    (r"nhận xu|lấy xu|tính chất nhận xu", 0.58, "Bình luận nhằm mục đích nhận xu"),
    (r"(chưa dùng|chưa xài|chưa mở|chưa thử).*(5\s*sao|nhận xu|tốt)", 0.45, "Chưa trải nghiệm thực tế đã chấm điểm cao"),
    (r"(rất tốt|tuyệt vời|siêu đẹp|siêu xịn).*(giao.*nhanh|đóng gói).*(5\s*sao|nên mua|ủng hộ)", 0.35, "Văn phong khen rập khuôn kiểu seeding"),
    (r"10\s*điểm|ngon bổ rẻ|mọi người nên mua", 0.22, "Chứa cụm từ quảng bá chung chung"),
]

NEGATIVE_WORDS = ["tệ", "rè", "hỏng", "lỗi", "thất vọng", "đau", "không vào điện", "bung chỉ", "broken", "terrible", "worst"]


def is_vietnamese(text: str) -> bool:
    return bool(VN_DIACRITICS.search(text or ""))


def batch_translate_vi_to_en(texts: list, enable_translate: bool = True) -> list:
    if not enable_translate or not HAS_TRANSLATOR:
        return texts
    vi_indices = [i for i, t in enumerate(texts) if is_vietnamese(t)]
    if not vi_indices:
        return texts

    translated = list(texts)
    translator = GoogleTranslator(source="vi", target="en")
    for start in range(0, len(vi_indices), 12):
        batch_idx = vi_indices[start : start + 12]
        batch_str = "\n###\n".join([texts[i].replace("\n", " ")[:350] for i in batch_idx])
        try:
            res = translator.translate(batch_str)
            parts = [p.strip() for p in res.split("###")]
            if len(parts) == len(batch_idx):
                for pos, orig_i in enumerate(batch_idx):
                    translated[orig_i] = parts[pos]
        except Exception:
            pass
    return translated


def highlight_terms(original_text: str, en_text: str, model, vectorizer) -> str:
    html = original_text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    for phrase in [
        "nhận xu", "lấy xu", "chưa dùng", "chưa xài", "chưa mở",
        "giao hàng siêu nhanh", "siêu nhanh", "mọi người nên mua", "5 sao", "10 điểm", "ngon bổ rẻ",
    ]:
        html = re.sub(re.escape(phrase), lambda m: f"<span class='hl-word'>{m.group(0)}</span>", html, flags=re.I)

    if not is_vietnamese(original_text) and hasattr(model, "coef_"):
        feats = vectorizer.get_feature_names_out()
        coefs = model.coef_[0]
        vec = vectorizer.transform([en_text])
        scored = sorted([(feats[j], coefs[j] * vec[0, j]) for j in vec.nonzero()[1] if coefs[j] > 0.25], key=lambda x: x[1], reverse=True)
        for word, _ in scored[:4]:
            if len(word) >= 3:
                html = re.sub(r"\b" + re.escape(word) + r"\b", lambda m: f"<span class='hl-word'>{m.group(0)}</span>", html, flags=re.I)
    return html


def analyze_product(product_data: dict, model, vectorizer, enable_translate: bool = True):
    df = pd.DataFrame(product_data["reviews"])
    if df.empty:
        return None

    df["rating"] = pd.to_numeric(df["rating"], errors="coerce").fillna(5).clip(1, 5).astype(int)
    df["text"] = df["text"].astype(str).str.strip()
    df["date"] = df.get("date", pd.Series([""] * len(df))).fillna("").astype(str)
    df["user"] = df.get("user", pd.Series([f"Khách #{i+1}" for i in range(len(df))])).fillna("Khách hàng").astype(str)

    en_texts = batch_translate_vi_to_en(df["text"].tolist(), enable_translate=enable_translate)
    X_vec = vectorizer.transform(en_texts)
    p_fake_list = (
        model.predict_proba(X_vec)[:, 1]
        if hasattr(model, "predict_proba")
        else 1 / (1 + np.exp(-model.decision_function(X_vec)))
    )

    dup_flags = [False] * len(df)
    if len(df) >= 2:
        sim_m = cosine_similarity(TfidfVectorizer(lowercase=True).fit_transform(df["text"].tolist()))
        for i in range(len(df)):
            if any(i != j and sim_m[i, j] >= 0.75 for j in range(len(df))):
                dup_flags[i] = True

    burst_dates = set()
    valid_5 = df[(df["date"] != "") & (df["rating"] == 5)]
    if len(valid_5) >= 4:
        for d_str, cnt in valid_5["date"].value_counts().items():
            if cnt >= 4 and (cnt / len(df)) >= 0.30:
                burst_dates.add(d_str)

    risk_scores, reasons_list, hl_list = [], [], []
    for i, row in df.iterrows():
        text, rating, date_str, p_fake = row["text"], row["rating"], row["date"], float(p_fake_list[i])
        pen, reasons = 0.0, []

        if p_fake >= 0.62:
            reasons.append(f"Văn phong giống mẫu tự động/seeding ({p_fake*100:.0f}%)")
        if dup_flags[i]:
            pen += 0.45
            reasons.append("Nội dung trùng lặp hoặc tương đồng cao với tài khoản khác")
        if date_str in burst_dates and rating == 5:
            pen += 0.28
            reasons.append(f"Nằm trong đợt tăng đột biến 5 sao ngày {date_str}")
        for pat, p_val, desc in VN_SEEDING_PATTERNS:
            if re.search(pat, text, re.I):
                pen += p_val
                reasons.append(desc)
        if rating == 5 and len(text.split()) <= 10 and not any(ch.isdigit() for ch in text):
            if not is_vietnamese(text) or any(w in text.lower() for w in ["tốt", "đẹp", "nhanh", "ok", "ổn"]):
                pen += 0.18
                reasons.append("Bình luận 5 sao quá ngắn, thiếu trải nghiệm cụ thể")
        if rating == 5 and any(nw in text.lower() for nw in NEGATIVE_WORDS):
            pen += 0.35
            reasons.append("Bất nhất giữa điểm 5 sao và nội dung phàn nàn")

        pen_cap = min(1.0, pen)
        if pen_cap == 0.0:
            final_r = p_fake
        elif pen_cap >= 0.50:
            final_r = min(0.99, max(0.65, 0.45 * p_fake + 0.55 * pen_cap))
        else:
            final_r = min(0.99, max(p_fake, 0.60 * p_fake + 0.40 * pen_cap))
        risk_scores.append(round(final_r, 4))
        reasons_list.append(" · ".join(dict.fromkeys(reasons)) if reasons else "Trải nghiệm chi tiết, tự nhiên")
        hl_list.append(highlight_terms(text, en_texts[i], model, vectorizer))

    df["risk_score"] = [round(r * 100, 1) for r in risk_scores]
    df["is_fake"] = [r >= 0.55 for r in risk_scores]
    df["label_pred"] = ["Nghi ngờ Seeding" if f else "Đánh giá thật" for f in df["is_fake"]]
    df["reasons"] = reasons_list
    df["highlighted_html"] = hl_list

    total = len(df)
    fake_cnt = int(df["is_fake"].sum())
    real_df = df[~df["is_fake"]]
    fake_rate = round((fake_cnt / total) * 100, 1) if total else 0.0
    orig_rating = round(float(df["rating"].mean()), 2)
    real_rating = round(float(real_df["rating"].mean()), 2) if len(real_df) > 0 else orig_rating
    drop = round(orig_rating - real_rating, 2)

    if fake_rate < 18 and drop < 0.35:
        grade, verdict = "A", "Đáng tin cậy — Phần lớn đánh giá phản ánh trải nghiệm thực tế"
    elif fake_rate < 40 and drop < 0.8:
        grade, verdict = "B", "Cần cân nhắc — Có dấu hiệu seeding lẫn trong tập đánh giá"
    else:
        grade, verdict = "C", "Cảnh báo seeding cao — Điểm hiển thị đang bị thổi phồng đáng kể"

    red_flags = []
    if dup_flags.count(True) >= 2:
        red_flags.append(f"Phát hiện **{dup_flags.count(True)} bình luận** có nội dung trùng lặp hoặc tương đồng cao giữa nhiều tài khoản.")
    if burst_dates:
        red_flags.append(f"Ghi nhận đợt **tăng đột biến đánh giá 5 sao** vào ngày: {', '.join(sorted(burst_dates))}.")
    xu_cnt = int(df["text"].str.contains(r"nhận xu|lấy xu|chưa dùng|chưa xài", case=False, regex=True).sum())
    if xu_cnt > 0:
        red_flags.append(f"Có **{xu_cnt} đánh giá** mang tính chất nhận xu hoặc chưa sử dụng thực tế.")
    if drop >= 0.4:
        red_flags.append(f"Điểm trung bình thực tế giảm **{drop:.2f} sao** (từ {orig_rating:.2f} xuống còn {real_rating:.2f}) sau khi loại bỏ seeding.")

    return {
        "product": product_data,
        "df": df,
        "total": total,
        "fake_count": fake_cnt,
        "real_count": total - fake_cnt,
        "fake_rate": fake_rate,
        "orig_rating": orig_rating,
        "real_rating": real_rating,
        "rating_drop": drop,
        "grade": grade,
        "verdict": verdict,
        "red_flags": red_flags,
        "pros_cons": summarize_pros_cons(df),
    }


# ==============================================================================
# 7. HIỂN THỊ BÁO CÁO & SO SÁNH 2 SHOP (PHONG CÁCH BIÊN TẬP CHUYÊN NGHIỆP)
# ==============================================================================
CHART_FONT = dict(family="Be Vietnam Pro, sans-serif", color="#0F172A", size=12)


def render_pros_cons_section(pc: dict):
    st.markdown(
        f"<div class='sec-head'><span class='sec-icon'>{SVG_ICONS['layers']}</span>Tóm tắt Ưu & Nhược điểm thực tế</div>"
        "<div class='sec-sub'>Tổng hợp tự động theo khía cạnh từ nhóm đánh giá thật sau khi đã lọc bỏ hoàn toàn các bình luận seeding.</div>",
        unsafe_allow_html=True,
    )
    if not pc or not pc.get("has_data"):
        st.warning("Chưa đủ đánh giá thật sau khi lọc seeding để tổng hợp ưu và nhược điểm.")
        return

    col_p, col_c = st.columns(2, gap="medium")
    with col_p:
        if pc["pros"]:
            rows_html = "".join([
                f"<div class='pc-row'>"
                f"<div class='pc-asp-line'><span class='pc-asp-name'>{it['aspect']}</span><span class='badge b-green'>{it['count']} lượt khen</span></div>"
                f"<div class='pc-quote'>" + "<br>".join([f"“{q[:135]}{'...' if len(q)>135 else ''}”" for q in it["quotes"]]) + "</div>"
                f"</div>"
                for it in pc["pros"]
            ])
        else:
            rows_html = "<div class='pc-row'><span style='font-size:13px; color:#64748B;'>Chưa ghi nhận ưu điểm nổi bật từ nhóm đánh giá thật.</span></div>"

        st.markdown(
            f"<div class='pc-panel pc-panel-pro'>"
            f"<div class='pc-head' style='color:#047857;'>{SVG_ICONS['check']} Ưu điểm nổi bật (Khách thật ghi nhận)</div>"
            f"{rows_html}</div>",
            unsafe_allow_html=True,
        )

    with col_c:
        if pc["cons"]:
            rows_html = "".join([
                f"<div class='pc-row'>"
                f"<div class='pc-asp-line'><span class='pc-asp-name'>{it['aspect']}</span><span class='badge b-red'>{it['count']} lượt phàn nàn</span></div>"
                f"<div class='pc-quote'>" + "<br>".join([f"“{q[:135]}{'...' if len(q)>135 else ''}”" for q in it["quotes"]]) + "</div>"
                f"</div>"
                for it in pc["cons"]
            ])
        else:
            rows_html = "<div class='pc-row'><span style='font-size:13px; color:#047857;'>Không ghi nhận phàn nàn đáng kể trong nhóm đánh giá thật.</span></div>"

        st.markdown(
            f"<div class='pc-panel pc-panel-con'>"
            f"<div class='pc-head' style='color:#B91C1C;'>{SVG_ICONS['alert']} Nhược điểm cần lưu ý (Khách thật phản ánh)</div>"
            f"{rows_html}</div>",
            unsafe_allow_html=True,
        )

    if not pc["aspect_df"].empty and len(pc["aspect_df"]) >= 2:
        st.write("")
        adf = pc["aspect_df"]
        fig_asp = go.Figure([
            go.Bar(name="Ưu điểm (Khen)", y=adf["Khía cạnh"], x=adf["Khen (Ưu điểm)"], orientation="h", marker_color="#0D9488"),
            go.Bar(name="Nhược điểm (Chê)", y=adf["Khía cạnh"], x=-adf["Chê (Nhược điểm)"], orientation="h", marker_color="#DC2626"),
        ])
        fig_asp.update_layout(
            title=dict(text="Phân bố Khen & Chê theo khía cạnh sản phẩm", font=dict(size=14, color="#0A1E3D")),
            font=CHART_FONT,
            barmode="relative",
            height=max(240, 44 * len(adf) + 90),
            margin=dict(l=16, r=16, t=48, b=20),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            xaxis=dict(title="Phàn nàn  ←  0  →  Khen ngợi", zeroline=True, zerolinecolor="#94A3B8", gridcolor="#F1F5F9"),
            yaxis=dict(gridcolor="#F1F5F9"),
            legend=dict(orientation="h", y=1.1, x=1, xanchor="right"),
        )
        st.plotly_chart(fig_asp, use_container_width=True)


def render_product_report(res: dict):
    prod, df = res["product"], res["df"]
    verdict_color = "#047857" if res["grade"] == "A" else "#B45309" if res["grade"] == "B" else "#B91C1C"

    st.markdown(
        f"""
        <div class="surface-card">
            <div style="display:flex; align-items:center; justify-content:space-between; gap:18px; flex-wrap:wrap;">
                <div style="flex:1; min-width:260px;">
                    <div style="margin-bottom:8px;">
                        <span class="badge b-navy">{prod.get('platform', 'Đa nền tảng TMĐT')}</span>
                        {'<span class="badge b-green">' + prod['price'] + '</span>' if prod.get('price') else ''}
                    </div>
                    <h3 style="margin:0 0 6px 0; color:#0A1E3D; font-size:20px; font-weight:800; letter-spacing:-0.2px;">{prod['name']}</h3>
                    <div style="font-size:13.5px; font-weight:600; color:{verdict_color};">{res['verdict']}</div>
                </div>
                <div style="text-align:center;">
                    <div style="font-size:10.5px; font-weight:700; color:#64748B; letter-spacing:0.8px; margin-bottom:5px;">HẠNG UY TÍN</div>
                    <div class="grade-square g-{res['grade']}">{res['grade']}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    c1.markdown(
        f"<div class='kpi-box'><div class='kpi-title'>Tổng đánh giá quét</div>"
        f"<div class='kpi-num'>{res['total']}</div>"
        f"<div class='kpi-meta'>Thật: <b>{res['real_count']}</b> · Nghi ảo: <b>{res['fake_count']}</b></div></div>",
        unsafe_allow_html=True,
    )
    r_col = "#047857" if res["fake_rate"] < 18 else "#B45309" if res["fake_rate"] < 40 else "#B91C1C"
    c2.markdown(
        f"<div class='kpi-box'><div class='kpi-title'>Tỷ lệ nghi Seeding</div>"
        f"<div class='kpi-num' style='color:{r_col};'>{res['fake_rate']}%</div>"
        f"<div class='kpi-meta'>Mô hình NLP + Luật hành vi</div></div>",
        unsafe_allow_html=True,
    )
    c3.markdown(
        f"<div class='kpi-box'><div class='kpi-title'>Điểm hiển thị gốc</div>"
        f"<div class='kpi-num'>{res['orig_rating']:.2f} <span style='font-size:19px; color:#D97706;'>★</span></div>"
        f"<div class='kpi-meta'>Trung bình trước khi lọc</div></div>",
        unsafe_allow_html=True,
    )
    drop_txt = f"Giảm {res['rating_drop']:.2f} sao so với gốc" if res["rating_drop"] > 0.05 else "Ổn định, sát với điểm gốc"
    drop_col = "#FCA5A5" if res["rating_drop"] >= 0.4 else "#6EE7B7"
    c4.markdown(
        f"<div class='kpi-box-navy'><div class='kpi-title' style='color:#93C5FD;'>Điểm sao thực tế</div>"
        f"<div class='kpi-num' style='color:#FFFFFF;'>{res['real_rating']:.2f} <span style='font-size:19px; color:#FBBF24;'>★</span></div>"
        f"<div class='kpi-meta' style='color:{drop_col}; font-weight:600;'>{drop_txt}</div></div>",
        unsafe_allow_html=True,
    )

    st.write("")
    if res["red_flags"]:
        bullets = "".join(["<li style='margin-bottom:4px;'>" + re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", rf) + "</li>" for rf in res["red_flags"]])
        st.markdown(
            f"<div class='notice-warn'>"
            f"<div class='notice-head' style='color:#B45309;'>{SVG_ICONS['alert']} Dấu hiệu bất thường phát hiện được</div>"
            f"<ul style='margin:0; padding-left:20px; color:#78350F; font-size:13.5px; line-height:1.6;'>{bullets}</ul>"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<div class='notice-ok'>"
            f"<div class='notice-head' style='color:#047857;'>{SVG_ICONS['check']} Không phát hiện dấu hiệu Seeding bất thường</div>"
            f"<div style='color:#065F46; font-size:13.5px;'>Tập đánh giá có cấu trúc ngôn ngữ tự nhiên, không ghi nhận tình trạng lặp nội dung hay bình luận nhận xu.</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    render_pros_cons_section(res["pros_cons"])
    st.write("")

    ch1, ch2 = st.columns([1.35, 1], gap="medium")
    with ch1:
        stars = [1, 2, 3, 4, 5]
        fig_bar = go.Figure([
            go.Bar(name="Hiển thị gốc", x=[f"{s} sao" for s in stars], y=[int((df["rating"] == s).sum()) for s in stars], marker_color="#CBD5E1"),
            go.Bar(name="Sau lọc Seeding", x=[f"{s} sao" for s in stars], y=[int(((df["rating"] == s) & (~df["is_fake"])).sum()) for s in stars], marker_color="#0A1E3D"),
        ])
        fig_bar.update_layout(
            title=dict(text="Phân bố số sao: Trước và Sau khi lọc", font=dict(size=14, color="#0A1E3D")),
            font=CHART_FONT,
            barmode="group",
            height=310,
            margin=dict(l=16, r=16, t=46, b=16),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            yaxis=dict(gridcolor="#F1F5F9"),
            legend=dict(orientation="h", y=1.08, x=1, xanchor="right"),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with ch2:
        fig_pie = px.pie(
            names=["Đánh giá thật", "Nghi ngờ Seeding"],
            values=[res["real_count"], res["fake_count"]],
            hole=0.62,
            color_discrete_sequence=["#0D9488", "#DC2626"],
            title="Tỷ trọng Đánh giá Thật / Ảo",
        )
        fig_pie.update_layout(
            title=dict(font=dict(size=14, color="#0A1E3D")),
            font=CHART_FONT,
            height=310,
            margin=dict(l=16, r=16, t=46, b=16),
            paper_bgcolor="#FFFFFF",
            legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    dated_df = df[df["date"] != ""]
    if len(dated_df) >= 3:
        daily = dated_df.groupby(["date", "label_pred"]).size().reset_index(name="Số lượng")
        fig_line = px.bar(
            daily,
            x="date",
            y="Số lượng",
            color="label_pred",
            color_discrete_map={"Đánh giá thật": "#0D9488", "Nghi ngờ Seeding": "#DC2626"},
            title="Biến động lượng đánh giá theo ngày",
        )
        fig_line.update_layout(
            title=dict(font=dict(size=14, color="#0A1E3D")),
            font=CHART_FONT,
            height=250,
            margin=dict(l=16, r=16, t=44, b=16),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            yaxis=dict(gridcolor="#F1F5F9"),
        )
        st.plotly_chart(fig_line, use_container_width=True)

    t_clean, t_fake, t_csv = st.tabs([
        f"Đánh giá sạch ({res['real_count']})",
        f"Đánh giá bị cảnh báo ({res['fake_count']})",
        "Bảng dữ liệu & Xuất CSV",
    ])
    with t_clean:
        clean_df = df[~df["is_fake"]].sort_values("risk_score")
        if clean_df.empty:
            st.warning("Không còn đánh giá nào đạt ngưỡng an toàn.")
        for _, row in clean_df.iterrows():
            stars_s = "★" * row["rating"] + "☆" * (5 - row["rating"])
            st.markdown(
                f"<div class='rev-card'>"
                f"<div class='rev-top'><div><span class='rev-author'>{row['user']}</span><span class='rev-stars'>{stars_s}</span><span class='rev-date'>{row['date']}</span></div>"
                f"<span class='badge b-green'>Tin cậy {100-row['risk_score']:.0f}%</span></div>"
                f"<div class='rev-body'>{row['text']}</div></div>",
                unsafe_allow_html=True,
            )

    with t_fake:
        fake_df = df[df["is_fake"]].sort_values("risk_score", ascending=False)
        if fake_df.empty:
            st.success("Không phát hiện bình luận nào có dấu hiệu seeding.")
        for _, row in fake_df.iterrows():
            stars_s = "★" * row["rating"] + "☆" * (5 - row["rating"])
            st.markdown(
                f"<div class='rev-card-flag'>"
                f"<div class='rev-top'><div><span class='rev-author'>{row['user']}</span><span class='rev-stars'>{stars_s}</span><span class='rev-date'>{row['date']}</span></div>"
                f"<span class='badge b-red'>Rủi ro {row['risk_score']:.0f}%</span></div>"
                f"<div class='rev-body'>{row['highlighted_html']}</div>"
                f"<div class='rev-reason'><b>Cơ sở nhận diện:</b> {row['reasons']}</div></div>",
                unsafe_allow_html=True,
            )

    with t_csv:
        out_df = df[["user", "date", "rating", "label_pred", "risk_score", "reasons", "text"]].rename(
            columns={"user": "Tài khoản", "date": "Ngày", "rating": "Sao", "label_pred": "Phân loại", "risk_score": "Rủi ro (%)", "reasons": "Lý do", "text": "Nội dung"}
        )
        st.dataframe(out_df, use_container_width=True, hide_index=True)
        st.download_button("Tải báo cáo kết quả (.CSV)", out_df.to_csv(index=False).encode("utf-8-sig"), "bao_cao_danh_gia_ao.csv", "text/csv")


def render_shop_comparison_result(res_a: dict, res_b: dict):
    score_a = res_a["real_rating"] - (res_a["fake_rate"] / 100.0) * 1.6
    score_b = res_b["real_rating"] - (res_b["fake_rate"] / 100.0) * 1.6
    a_wins = score_a >= score_b
    win_label = "Shop A" if a_wins else "Shop B"
    lose_label = "Shop B" if a_wins else "Shop A"
    win_r = res_a if a_wins else res_b
    lose_r = res_b if a_wins else res_a

    if win_r["orig_rating"] <= lose_r["orig_rating"] and win_r["real_rating"] > lose_r["real_rating"]:
        insight_note = (
            f"Dù {lose_label} hiển thị điểm gốc cao hơn ({lose_r['orig_rating']:.2f} so với {win_r['orig_rating']:.2f}), "
            f"sau khi loại bỏ <b>{lose_r['fake_rate']}% đánh giá nghi seeding</b>, điểm thực tế tụt xuống chỉ còn <b>{lose_r['real_rating']:.2f} sao</b>. "
            f"{win_label} là lựa chọn đáng tin cậy hơn."
        )
    else:
        insight_note = (
            f"{win_label} dẫn đầu về độ minh bạch với điểm thực tế <b>{win_r['real_rating']:.2f} sao</b> "
            f"và tỷ lệ nghi seeding chỉ <b>{win_r['fake_rate']}%</b> (so với {lose_r['real_rating']:.2f} sao và {lose_r['fake_rate']}% của {lose_label})."
        )

    st.markdown(
        f"""
        <div class="verdict-bar">
            <div class="verdict-icon">{SVG_ICONS['award']}</div>
            <div>
                <div style="font-size:15.5px; font-weight:800; margin-bottom:4px; color:#FFFFFF;">Đề xuất lựa chọn {win_label}: {win_r['product']['name']}</div>
                <div style="font-size:13.5px; line-height:1.58; color:#CBD5E1;">{insight_note}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2, gap="medium")
    for col, tag, is_win, r in [(col1, "SHOP A", a_wins, res_a), (col2, "SHOP B", not a_wins, res_b)]:
        card_cls = "shop-box-win" if is_win else "shop-box"
        win_pill = "<span class='badge b-green'>Đề xuất chọn</span>" if is_win else "<span class='badge b-amber'>Rủi ro cao hơn</span>"
        price_pill = f"<span class='badge b-navy'>{r['product']['price']}</span>" if r["product"].get("price") else ""
        top_pros = [f"{p['aspect']} ({p['count']})" for p in r["pros_cons"]["pros"][:2]]
        top_cons = [f"{c['aspect']} ({c['count']})" for c in r["pros_cons"]["cons"][:2]]
        pros_str = ", ".join(top_pros) if top_pros else "Chưa nổi bật"
        cons_str = ", ".join(top_cons) if top_cons else "Không đáng kể"

        col.markdown(
            f"""
            <div class="{card_cls}">
                <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:10px; margin-bottom:12px;">
                    <div>
                        <div style="font-size:11.5px; font-weight:700; color:#64748B; letter-spacing:0.6px;">{tag} &nbsp;{win_pill} {price_pill}</div>
                        <h4 style="margin:7px 0 0 0; color:#0A1E3D; font-size:16px; font-weight:800; line-height:1.35;">{r['product']['name']}</h4>
                    </div>
                    <div class="grade-square-sm g-{r['grade']}">{r['grade']}</div>
                </div>
                <div class="stat-row"><span style="color:#64748B;">Đánh giá đã phân tích</span><b>{r['total']} (Thật: {r['real_count']} · Ảo: {r['fake_count']})</b></div>
                <div class="stat-row"><span style="color:#64748B;">Điểm hiển thị trên sàn</span><b>{r['orig_rating']:.2f} ★</b></div>
                <div class="stat-row"><span style="color:#0A1E3D; font-weight:700;">Điểm sao thực tế sau lọc</span><b style="font-size:18px; color:#0A1E3D;">{r['real_rating']:.2f} ★</b></div>
                <div class="stat-row"><span style="color:#64748B;">Tỷ lệ nghi ngờ Seeding</span><b style="color:{'#B91C1C' if r['fake_rate']>=35 else '#B45309' if r['fake_rate']>=18 else '#047857'};">{r['fake_rate']}%</b></div>
                <div style="margin-top:12px; padding:10px 12px; background:#F8FAFC; border-radius:8px; border:1px solid #E2E8F0; font-size:12.8px; line-height:1.55;">
                    <div style="color:#047857; margin-bottom:4px;"><b>Ưu điểm thật:</b> {pros_str}</div>
                    <div style="color:#B91C1C;"><b>Cần lưu ý:</b> {cons_str}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    ch_star, ch_fake = st.columns([1.25, 1], gap="medium")
    with ch_star:
        fig_s = go.Figure([
            go.Bar(name="Sao hiển thị gốc", x=["Shop A", "Shop B"], y=[res_a["orig_rating"], res_b["orig_rating"]], marker_color="#CBD5E1", text=[f"{res_a['orig_rating']:.2f}", f"{res_b['orig_rating']:.2f}"], textposition="outside"),
            go.Bar(name="Sao thực tế sau lọc", x=["Shop A", "Shop B"], y=[res_a["real_rating"], res_b["real_rating"]], marker_color="#0A1E3D", text=[f"{res_a['real_rating']:.2f}", f"{res_b['real_rating']:.2f}"], textposition="outside"),
        ])
        fig_s.update_layout(
            title=dict(text="Đối chiếu Điểm sao Gốc và Thực tế", font=dict(size=14, color="#0A1E3D")),
            font=CHART_FONT,
            barmode="group",
            yaxis=dict(range=[0, 5.7], gridcolor="#F1F5F9"),
            height=305,
            margin=dict(l=16, r=16, t=48, b=16),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            legend=dict(orientation="h", y=1.08, x=1, xanchor="right"),
        )
        st.plotly_chart(fig_s, use_container_width=True)

    with ch_fake:
        fig_f = go.Figure([
            go.Bar(
                x=["Shop A", "Shop B"],
                y=[res_a["fake_rate"], res_b["fake_rate"]],
                marker_color=[
                    "#DC2626" if res_a["fake_rate"] >= 35 else "#D97706" if res_a["fake_rate"] >= 18 else "#0D9488",
                    "#DC2626" if res_b["fake_rate"] >= 35 else "#D97706" if res_b["fake_rate"] >= 18 else "#0D9488",
                ],
                text=[f"{res_a['fake_rate']}%", f"{res_b['fake_rate']}%"],
                textposition="outside",
            )
        ])
        fig_f.update_layout(
            title=dict(text="Tỷ lệ nghi ngờ Seeding (%)", font=dict(size=14, color="#0A1E3D")),
            font=CHART_FONT,
            yaxis=dict(range=[0, max(100, res_a["fake_rate"] + 15, res_b["fake_rate"] + 15)], gridcolor="#F1F5F9"),
            height=305,
            margin=dict(l=16, r=16, t=48, b=16),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_f, use_container_width=True)

    with st.expander("Xem chi tiết trích dẫn Ưu và Nhược điểm của từng Shop"):
        ec1, ec2 = st.columns(2)
        with ec1:
            st.markdown(f"**SHOP A — {res_a['product']['name']}**")
            for p in res_a["pros_cons"]["pros"][:3]:
                st.markdown(f"- **Ưu điểm ({p['aspect']}):** “{p['quotes'][0]}”")
            for c in res_a["pros_cons"]["cons"][:3]:
                st.markdown(f"- **Nhược điểm ({c['aspect']}):** “{c['quotes'][0]}”")
        with ec2:
            st.markdown(f"**SHOP B — {res_b['product']['name']}**")
            for p in res_b["pros_cons"]["pros"][:3]:
                st.markdown(f"- **Ưu điểm ({p['aspect']}):** “{p['quotes'][0]}”")
            for c in res_b["pros_cons"]["cons"][:3]:
                st.markdown(f"- **Nhược điểm ({c['aspect']}):** “{c['quotes'][0]}”")


# ==============================================================================
# 8. GIAO DIỆN CHÍNH — THANH ĐIỀU HƯỚNG + BÌA NAVY VIDEO + 3 TAB CHUYÊN NGHIỆP
# ==============================================================================
model, vectorizer, model_status = load_ml_model()
video_b64, video_name = find_hero_video_b64()

with st.sidebar:
    st.markdown("### Cài đặt hệ thống")
    enable_translate = st.toggle("Tự động dịch Việt sang Anh cho lõi Kaggle", value=True)
    st.divider()
    st.markdown(
        f"**Thông số kỹ thuật:**\n"
        f"- Lõi phân loại NLP: `{model_status}`\n"
        f"- Nhận diện chữ OCR: `{'EasyOCR Sẵn sàng' if HAS_EASYOCR else 'Chưa cài easyocr'}`\n"
        f"- Video bìa Hero: `{video_name if video_name else 'Nền lưới Navy mặc định'}`"
    )
    if not video_name:
        st.caption("Đặt tệp video tên hero_bg.mp4 cùng thư mục với app.py để hiển thị trực tiếp trên bìa.")
    st.info("Khi đã huấn luyện bộ dữ liệu Kaggle (40.432 dòng), đặt model.pkl và vectorizer.pkl vào thư mục models/ để tự động nâng cấp.")

# --- TOP BAR GỌN GÀNG ---
st.markdown(
    f"""
    <div class="top-nav">
        <div class="brand-group">
            <div class="brand-mark">{SVG_ICONS['shield']}</div>
            <div>
                <div class="brand-name">HỆ THỐNG ĐÁNH GIÁ ẢO/ SEEDING</div>
                <div class="brand-sub">Nền tảng phân tích độ tin cậy nhận xét thương mại điện tử</div>
            </div>
        </div>
        <div class="nav-status">
            <span class="status-dot"></span>
            Hệ thống Python sẵn sàng
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- BÌA HERO 2 CỘT CÂN ĐỐI (VIDEO NỀN XANH NAVY + QUY TRÌNH 3 BƯỚC GỌN TRONG KHUNG) ---
hero_bg_layer = (
    f'<video class="hero-video" autoplay loop muted playsinline>'
    f'<source src="data:video/mp4;base64,{video_b64}" type="video/mp4">'
    f'</video>'
    if video_b64
    else '<div class="hero-grid-bg"></div>'
)

st.markdown(
    f"""
    <div class="hero-shell">
        {hero_bg_layer}
        <div class="hero-scrim"></div>
        <div class="hero-layout">
            <div>
                <div class="hero-kicker">Phân tích minh bạch dữ liệu người tiêu dùng</div>
                <h1 class="hero-h1">HỆ THỐNG ĐÁNH GIÁ ẢO/ SEEDING</h1>
                <p class="hero-lead">
                    Loại bỏ nhiễu từ các bình luận <strong>5 sao công nghiệp</strong> và đánh giá <strong>nhận xu</strong> trước khi bạn đặt mua.
                    Chỉ cần tải ảnh chụp màn hình nhận xét, hệ thống trả về <strong>Điểm sao thực tế</strong> cùng bản tóm tắt <strong>Ưu – Nhược điểm</strong> khách quan nhất.
                </p>
                <div class="platform-row">
                    <span class="platform-label">Tương thích mọi nền tảng:</span>
                    <span class="platform-tag">Shopee</span>
                    <span class="platform-tag">TikTok Shop</span>
                    <span class="platform-tag">Lazada</span>
                    <span class="platform-tag">Tiki</span>
                    <span class="platform-tag">Website</span>
                </div>
            </div>
            <div class="hero-flow-panel">
                <div class="flow-header">Cách hoạt động chỉ trong 3 bước</div>
                <div class="flow-item">
                    <div class="flow-num">01</div>
                    <div>
                        <div class="flow-title">Tải ảnh chụp màn hình đánh giá</div>
                        <p class="flow-desc">Chụp 1–3 ảnh phần bình luận từ điện thoại hoặc máy tính, không cần đăng nhập hay cài tiện ích.</p>
                    </div>
                </div>
                <div class="flow-item">
                    <div class="flow-num">02</div>
                    <div>
                        <div class="flow-title">Lọc bình luận Seeding đa lớp</div>
                        <p class="flow-desc">Tự động đọc chữ (OCR), phân tích văn phong rập khuôn, trùng lặp nội dung và dấu hiệu nhận xu.</p>
                    </div>
                </div>
                <div class="flow-item">
                    <div class="flow-num">03</div>
                    <div>
                        <div class="flow-title">Xem Điểm thực &amp; So sánh 2 Shop</div>
                        <p class="flow-desc">Nhận ngay Điểm sao thực tế, xếp hạng A/B/C, tóm tắt Ưu – Nhược điểm thật và đặt 2 Shop lên bàn cân.</p>
                    </div>
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "active_result" not in st.session_state:
    st.session_state["active_result"] = None
if "scanned_history" not in st.session_state:
    st.session_state["scanned_history"] = []
if "last_ocr_logs" not in st.session_state:
    st.session_state["last_ocr_logs"] = None
if "compare_results" not in st.session_state:
    st.session_state["compare_results"] = None

# --- 3 TAB CHUYÊN NGHIỆP (KHÔNG EMOJI, CĂN CHỈNH ĐỒNG ĐỀU) ---
tab_ocr, tab_compare, tab_batch = st.tabs([
    "Thẩm định sản phẩm",
    "So sánh 2 Shop",
    "Phân tích CSV & Kiểm tra lẻ",
])

# ------------------------------------------------------------------------------
# TAB 1: THẨM ĐỊNH SẢN PHẨM (BỐ CỤC 2 CỘT CÂN XỨNG — KHÔNG KHOẢNG TRỐNG THỪA)
# ------------------------------------------------------------------------------
with tab_ocr:
    with st.container(border=True):
        st.markdown(
            f"<div class='sec-head'><span class='sec-icon'>{SVG_ICONS['scan']}</span>Tải ảnh chụp màn hình mục đánh giá sản phẩm</div>"
            "<div class='sec-sub'>Dùng chung cho mọi sàn thương mại điện tử và website. Tải từ 1 đến nhiều ảnh để có đánh giá toàn diện hơn.</div>",
            unsafe_allow_html=True,
        )
        if not HAS_EASYOCR:
            st.warning("Chưa cài đặt thư viện EasyOCR cho chức năng đọc ảnh. Chạy lệnh `pip install easyocr` trong Terminal rồi mở lại ứng dụng.")

        col_up, col_meta = st.columns([1.45, 1], gap="large")
        with col_up:
            uploaded_imgs = st.file_uploader(
                "Chọn hoặc kéo thả ảnh chụp màn hình bình luận (.JPG, .PNG, .WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
                key="tab1_ocr_upload",
            )
            if uploaded_imgs:
                prev_cols = st.columns(min(4, len(uploaded_imgs)))
                for col_p, uf in zip(prev_cols, uploaded_imgs[:4]):
                    col_p.image(uf, caption=uf.name, use_container_width=True)

        with col_meta:
            prod_name_in = st.text_input("Tên sản phẩm / Cửa hàng (tùy chọn)", placeholder="Ví dụ: Shop ABC — Tai nghe AirPods 4")
            plat_in = st.selectbox("Nền tảng chụp ảnh", ["Shopee", "TikTok Shop", "Lazada", "Tiki", "Thế Giới Di Động", "Website khác"])
            st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
            run_ocr_btn = st.button("Phân tích ảnh đánh giá", type="primary", use_container_width=True, disabled=not bool(uploaded_imgs))
            run_demo_img_btn = st.button("Chạy thử trên ảnh chụp mẫu", use_container_width=True)

        st.markdown("<div class='micro-label'>Hoặc trải nghiệm nhanh với bộ dữ liệu sản phẩm mẫu</div>", unsafe_allow_html=True)
        s1, s2, s3, s4 = st.columns(4, gap="small")
        picked_sample = None
        if s1.button("Tai nghe ANC · Seeding cao", use_container_width=True):
            picked_sample = "tai_nghe_shop_a"
        if s2.button("Bình giữ nhiệt · Uy tín cao", use_container_width=True):
            picked_sample = "binh_giu_nhiet_uy_tin"
        if s3.button("Kem chống nắng · Cảnh báo", use_container_width=True):
            picked_sample = "kcn_shop_a"
        if s4.button("Memory Pillow · Tiếng Anh", use_container_width=True):
            picked_sample = "english_kaggle_pillow"

    if picked_sample:
        st.session_state["last_ocr_logs"] = None
        with st.spinner("Đang phân tích seeding và tổng hợp ưu nhược điểm..."):
            st.session_state["active_result"] = analyze_product(SAMPLE_PRODUCTS[picked_sample], model, vectorizer, enable_translate)

    if run_demo_img_btn:
        demo_pil = create_demo_screenshot_image()
        st.image(demo_pil, caption="Ảnh chụp màn hình đánh giá mẫu tạo trực tiếp bằng Python", width=560)
        if HAS_EASYOCR:
            with st.spinner("Đang chạy EasyOCR đọc nội dung và nhận diện số sao từ ảnh mẫu..."):
                revs, logs, err = extract_reviews_from_screenshots([demo_pil])
            if err:
                st.error(err)
            elif revs:
                pdata = {"name": "Sản phẩm từ Ảnh chụp màn hình mẫu", "platform": "Quét OCR mẫu", "price": "", "reviews": revs}
                st.session_state["last_ocr_logs"] = logs
                st.session_state["active_result"] = analyze_product(pdata, model, vectorizer, enable_translate)
                st.session_state["scanned_history"].insert(0, pdata)
        else:
            st.info("Chạy lệnh `pip install easyocr` để kích hoạt quét OCR trên tấm ảnh mẫu này.")

    if run_ocr_btn and uploaded_imgs:
        pil_list = [Image.open(uf) for uf in uploaded_imgs]
        with st.spinner("Bước 1/2: Đang trích xuất văn bản và số sao từ ảnh chụp màn hình..."):
            revs, logs, err = extract_reviews_from_screenshots(pil_list)
        if err:
            st.error(err)
        elif not revs:
            st.warning("Chưa tách được bình luận hoàn chỉnh từ ảnh vừa tải. Hãy chụp rõ phần nội dung bình luận rồi thử lại.")
            st.session_state["last_ocr_logs"] = logs
        else:
            pdata = {
                "name": prod_name_in.strip() or f"Sản phẩm từ {plat_in} ({datetime.now().strftime('%H:%M')})",
                "platform": f"{plat_in} · Quét OCR ({len(pil_list)} ảnh)",
                "price": "",
                "reviews": revs,
            }
            with st.spinner(f"Bước 2/2: Đã đọc {len(revs)} đánh giá. Đang lọc Seeding và tóm tắt Ưu – Nhược điểm..."):
                st.session_state["last_ocr_logs"] = logs
                st.session_state["active_result"] = analyze_product(pdata, model, vectorizer, enable_translate)
                st.session_state["scanned_history"].insert(0, pdata)

    if st.session_state["last_ocr_logs"]:
        with st.expander("Xem văn bản thô trích xuất từ ảnh (OCR)"):
            for img_lbl, lines_list in st.session_state["last_ocr_logs"]:
                st.markdown(f"**{img_lbl}** ({len(lines_list)} dòng):")
                st.code("\n".join(lines_list) if lines_list else "(Trống)", language="text")

    if st.session_state["active_result"]:
        st.write("")
        render_product_report(st.session_state["active_result"])

# ------------------------------------------------------------------------------
# TAB 2: SO SÁNH 2 SHOP TỰ CHỌN BÁN CÙNG 1 SẢN PHẨM
# ------------------------------------------------------------------------------
with tab_compare:
    with st.container(border=True):
        st.markdown(
            f"<div class='sec-head'><span class='sec-icon'>{SVG_ICONS['scale']}</span>So sánh độ uy tín giữa 2 Shop bán cùng 1 sản phẩm</div>"
            "<div class='sec-sub'>Tự tải ảnh chụp đánh giá của 2 cửa hàng bạn đang phân vân, chọn từ lịch sử đã quét, hoặc chạy nhanh cặp mẫu bên dưới.</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='micro-label' style='margin-top:4px;'>Trải nghiệm nhanh trên cặp 2 Shop bán cùng mặt hàng</div>", unsafe_allow_html=True)
        dp1, dp2 = st.columns(2, gap="small")
        quick_pair = None
        if dp1.button(COMPARE_DEMO_PAIRS["pair_tai_nghe"]["label"], use_container_width=True):
            quick_pair = "pair_tai_nghe"
        if dp2.button(COMPARE_DEMO_PAIRS["pair_kcn"]["label"], use_container_width=True):
            quick_pair = "pair_kcn"

        st.markdown("<div class='micro-label' style='margin-top:18px;'>Hoặc tự chọn dữ liệu riêng cho từng Shop</div>", unsafe_allow_html=True)

        history_list = st.session_state["scanned_history"]
        sample_shop_keys = ["tai_nghe_shop_a", "tai_nghe_shop_b", "kcn_shop_a", "kcn_shop_b"]

        def build_shop_input_panel(slot_label: str, slot_key: str, default_sample_idx: int):
            st.markdown(f"<div style='font-size:14px; font-weight:700; color:#0A1E3D; margin-bottom:8px;'>{slot_label}</div>", unsafe_allow_html=True)
            mode_options = ["Tải ảnh chụp đánh giá", "Chọn từ Shop mẫu"]
            if history_list:
                mode_options.insert(1, "Chọn từ lịch sử vừa quét")

            mode = st.radio(
                f"Nguồn dữ liệu {slot_label}",
                mode_options,
                key=f"mode_{slot_key}",
                horizontal=True,
                label_visibility="collapsed",
            )
            if mode == "Tải ảnh chụp đánh giá":
                s_name = st.text_input(
                    f"Tên {slot_label}",
                    placeholder=f"Nhập tên {slot_label} (tùy chọn)",
                    key=f"name_{slot_key}",
                )
                s_files = st.file_uploader(
                    f"Ảnh chụp đánh giá của {slot_label}",
                    type=["jpg", "jpeg", "png", "webp"],
                    accept_multiple_files=True,
                    key=f"files_{slot_key}",
                )
                return ("upload", s_name, s_files)
            elif mode == "Chọn từ lịch sử vừa quét":
                h_idx = st.selectbox(
                    f"Chọn từ lịch sử cho {slot_label}",
                    list(range(len(history_list))),
                    format_func=lambda i: f"{history_list[i]['name'][:48]} ({len(history_list[i]['reviews'])} đánh giá)",
                    key=f"hist_{slot_key}",
                )
                return ("history", h_idx, None)
            else:
                sk = st.selectbox(
                    f"Chọn dữ liệu mẫu cho {slot_label}",
                    sample_shop_keys,
                    index=default_sample_idx,
                    format_func=lambda k: SAMPLE_PRODUCTS[k]["name"],
                    key=f"samp_{slot_key}",
                )
                return ("sample", sk, None)

        col_a, col_b = st.columns(2, gap="medium")
        with col_a:
            with st.container(border=True):
                cfg_a = build_shop_input_panel("Shop A", "shop_a", default_sample_idx=0)
        with col_b:
            with st.container(border=True):
                cfg_b = build_shop_input_panel("Shop B", "shop_b", default_sample_idx=1)

        st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
        run_cmp_btn = st.button("Đối chiếu Shop A và Shop B", type="primary", use_container_width=True)

    def resolve_shop_payload(cfg, fallback_name: str):
        kind, val, files = cfg
        if kind == "sample":
            return SAMPLE_PRODUCTS[val], None
        if kind == "history":
            return history_list[val], None
        if not files:
            return None, f"Vui lòng tải ít nhất 1 ảnh chụp đánh giá cho {fallback_name}."
        pil_imgs = [Image.open(f) for f in files]
        revs, _, err = extract_reviews_from_screenshots(pil_imgs)
        if err:
            return None, err
        if not revs:
            return None, f"OCR chưa đọc được bình luận chữ từ ảnh của {fallback_name}. Vui lòng chọn ảnh rõ nét hơn."
        return {
            "name": (val or "").strip() or f"{fallback_name} ({len(pil_imgs)} ảnh OCR)",
            "platform": f"Quét OCR ({len(pil_imgs)} ảnh)",
            "price": "",
            "reviews": revs,
        }, None

    if quick_pair:
        with st.spinner("Đang lọc seeding và đối chiếu 2 cửa hàng..."):
            pa = COMPARE_DEMO_PAIRS[quick_pair]["shop_a"]
            pb = COMPARE_DEMO_PAIRS[quick_pair]["shop_b"]
            st.session_state["compare_results"] = (
                analyze_product(pa, model, vectorizer, enable_translate),
                analyze_product(pb, model, vectorizer, enable_translate),
            )

    if run_cmp_btn:
        with st.spinner("Đang xử lý dữ liệu và đối chiếu 2 cửa hàng..."):
            data_a, err_a = resolve_shop_payload(cfg_a, "Shop A")
            data_b, err_b = resolve_shop_payload(cfg_b, "Shop B")
        if err_a:
            st.warning(err_a)
        elif err_b:
            st.warning(err_b)
        else:
            with st.spinner("Đang chấm điểm tin cậy và tổng hợp ưu nhược điểm cho cả 2 cửa hàng..."):
                st.session_state["compare_results"] = (
                    analyze_product(data_a, model, vectorizer, enable_translate),
                    analyze_product(data_b, model, vectorizer, enable_translate),
                )

    if st.session_state["compare_results"]:
        res_a, res_b = st.session_state["compare_results"]
        render_shop_comparison_result(res_a, res_b)

# ------------------------------------------------------------------------------
# TAB 3: PHÂN TÍCH HÀNG LOẠT CSV & KIỂM TRA 1 BÌNH LUẬN LẺ
# ------------------------------------------------------------------------------
with tab_batch:
    col_s, col_c = st.columns([1, 1.15], gap="medium")
    with col_s:
        with st.container(border=True):
            st.markdown(
                f"<div class='sec-head'><span class='sec-icon'>{SVG_ICONS['search']}</span>Kiểm tra nhanh 1 bình luận lẻ</div>"
                "<div class='sec-sub'>Nhập một đoạn nhận xét bất kỳ (tiếng Việt hoặc tiếng Anh) để dự đoán mức độ rủi ro seeding.</div>",
                unsafe_allow_html=True,
            )
            s_star = st.slider("Số sao đi kèm", 1, 5, 5)
            s_txt = st.text_area(
                "Nội dung bình luận",
                value="Love this! Well made, sturdy, and very comfortable. Great product for the price!",
                height=130,
            )
            if st.button("Phân tích bình luận", type="primary", use_container_width=True):
                if s_txt.strip():
                    mini = {"name": "Kiểm tra đơn lẻ", "reviews": [{"user": "Khách kiểm tra", "date": "", "rating": s_star, "text": s_txt.strip()}]}
                    rs = analyze_product(mini, model, vectorizer, enable_translate)
                    row = rs["df"].iloc[0]
                    if row["is_fake"]:
                        st.error(f"**Nghi ngờ đánh giá ảo / Seeding** — Mức rủi ro: **{row['risk_score']:.1f}%**")
                    else:
                        st.success(f"**Đánh giá thật / Tự nhiên** — Độ tin cậy: **{100 - row['risk_score']:.1f}%**")
                    st.markdown(f"**Từ khóa nhận diện:** {row['highlighted_html']}", unsafe_allow_html=True)
                    st.caption(f"Cơ sở đánh giá: {row['reasons']}")

    with col_c:
        with st.container(border=True):
            st.markdown(
                f"<div class='sec-head'><span class='sec-icon'>{SVG_ICONS['file']}</span>Phân tích hàng loạt từ tệp CSV</div>"
                "<div class='sec-sub'>Phục vụ nhà bán hàng hoặc kiểm thử tập dữ liệu Kaggle (cần có cột <code>text</code> hoặc <code>text_</code>).</div>",
                unsafe_allow_html=True,
            )
            up_csv = st.file_uploader("Chọn hoặc kéo thả tệp .CSV", type=["csv"])
            if up_csv is not None:
                try:
                    raw_df = pd.read_csv(up_csv)
                    tcol = next((c for c in ["text", "text_", "review", "content", "comment"] if c in raw_df.columns), None)
                    if not tcol:
                        st.error("Tệp CSV cần có cột văn bản (text, text_, review hoặc content).")
                    else:
                        lim = st.slider("Số dòng phân tích", 10, min(200, len(raw_df)), min(50, len(raw_df)))
                        if st.button("Chạy phân tích tệp CSV", type="primary", use_container_width=True):
                            sub = raw_df.head(lim)
                            revs = [{
                                "user": str(r["user"]) if "user" in sub.columns else f"User_{idx+1}",
                                "date": str(r["date"])[:10] if "date" in sub.columns else "",
                                "rating": r["rating"] if "rating" in sub.columns else 5,
                                "text": str(r[tcol]),
                            } for idx, r in sub.iterrows()]
                            csv_prod = {"name": f"Dữ liệu từ tệp: {up_csv.name}", "platform": "Phân tích hàng loạt CSV", "price": "", "reviews": revs}
                            with st.spinner("Đang lọc seeding và tóm tắt ưu nhược điểm cho tệp CSV..."):
                                st.session_state["csv_res_py"] = analyze_product(csv_prod, model, vectorizer, enable_translate)
                except Exception as e:
                    st.error(f"Không thể đọc tệp CSV: {e}")

    if st.session_state.get("csv_res_py"):
        st.write("")
        render_product_report(st.session_state["csv_res_py"])
