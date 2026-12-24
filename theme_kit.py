"""
Theme Kit — Design system "or & crème" pour apps Streamlit.

Palette signature : crème #f7f1e6, bronze #9a7b4f, encre #2a1f11.
Inspiré des dashboards premium : hero dégradé, mascotte SVG animée
 assortie à chaque projet, cartes métriques, upload 3D, micro-animations.

Usage :
    from theme_kit import inject, hero, section, mascot_html, brand

    inject()                                   # injecte le CSS une fois
    st.markdown(hero(kicker="RAG", title="Analyse documentaire",
                     subtitle="...", mascot=mascot_html("docs", "Je lis vos documents")),
                unsafe_allow_html=True)
"""
import base64

import streamlit as st

# ── Palette ────────────────────────────────────────────────────────────────
CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root {
    --ice: #f7f1e6;
    --paper: #fffdf8;
    --navy-900: #2a1f11;
    --navy: #3a2c17;
    --dark: #241b10;
    --blue-800: #7f633e;
    --blue: #9a7b4f;
    --blue-600: #a97f56;
    --azure: #c8a068;
    --sky: #d9bc8a;
    --teal: #2FA38A;
    --green: #2E9E6B;
    --amber: #B7791F;
    --danger: #B4443A;
    --muted: #7a6a52;
    --line: rgba(42, 31, 17, .12);
    --shadow: 0 14px 40px rgba(58, 44, 23, .10);
    --sand: #F3E2C5;
    --sand-soft: #FBF4E6;
    --sand-deep: #D9BC8A;
    --sand-ink: #6d5327;
}

html, body, [class*="css"] {
    font-family: Inter, ui-sans-serif, system-ui, -apple-system,
                 BlinkMacSystemFont, "Segoe UI", sans-serif;
}

.stApp {
    background:
        radial-gradient(900px 520px at 96% -6%, rgba(216, 180, 120, .28), transparent 60%),
        radial-gradient(820px 540px at -6% 106%, rgba(243, 226, 197, .95), transparent 62%),
        linear-gradient(180deg, #FBF7EE 0%, #F5EDDF 55%, #F7F0E2 100%) !important;
    color: var(--dark);
}

[data-testid="stHeader"] {background: transparent;}

.block-container {
    max-width: 1440px;
    padding-top: 1rem;
    padding-bottom: 6rem;
}

#MainMenu {visibility: hidden;}
footer {display: none;}

[data-testid="stToolbarActions"],
[data-testid="stMainMenu"],
[data-testid="stDeployButton"],
.stDeployButton {display: none !important;}

[data-testid="stToolbar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] {
    visibility: visible !important;
    display: flex !important;
    z-index: 1000001 !important;
}
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] button,
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarHeader"] button {
    background: transparent !important;
    border: 0 !important;
    box-shadow: none !important;
    color: #F3E2C5 !important;
}
[data-testid="stSidebarCollapsedControl"] button:hover,
[data-testid="stExpandSidebarButton"]:hover,
[data-testid="collapsedControl"] button:hover,
[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="stSidebarHeader"] button:hover {
    background: rgba(243, 226, 197, .12) !important;
    color: #FFFFFF !important;
}
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stExpandSidebarButton"] svg,
[data-testid="collapsedControl"] svg,
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebarHeader"] button svg,
[data-testid="stSidebarCollapsedControl"] [data-testid="stIconMaterial"],
[data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"],
[data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"],
[data-testid="stSidebarHeader"] button [data-testid="stIconMaterial"] {
    color: #F3E2C5 !important;
    fill: #F3E2C5 !important;
}
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stExpandSidebarButton"],
[data-testid="collapsedControl"] button,
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stExpandSidebarButton"] svg,
[data-testid="collapsedControl"] svg,
[data-testid="stSidebarCollapsedControl"] [data-testid="stIconMaterial"],
[data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"] {
    color: #8a6a2f !important;
    fill: #8a6a2f !important;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #241b10 0%, var(--navy) 60%, #5c4326 140%) !important;
    border-right: 0;
}
.brand-wrap {padding: 1rem .15rem 1.2rem;}
.brand-mark {
    width: 52px; height: 52px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    background: radial-gradient(circle at 35% 30%, #F3E2C5 0%, var(--azure) 35%, var(--blue) 80%);
    color: #fff; font-size: 1.4rem; font-weight: 900;
    border: 3px solid rgba(255, 255, 255, .35);
    box-shadow: 0 12px 28px rgba(0, 0, 0, .22);
    margin-bottom: 14px;
}
.brand-title {color: #fff; font-size: 1.18rem; font-weight: 800; letter-spacing: -.02em;}
.brand-sub {color: rgba(255, 255, 255, .55); font-size: .74rem; margin-top: 4px;}
.status-box {
    margin-top: 12px; padding: 12px 13px; border-radius: 14px;
    display: flex; gap: 9px; align-items: center;
    border: 1px solid rgba(255, 255, 255, .10); background: rgba(255, 255, 255, .06);
    color: rgba(255, 255, 255, .88); font-size: .77rem; font-weight: 650;
}
.status-dot {width: 8px; height: 8px; border-radius: 50%; background: #5BD6A0; box-shadow: 0 0 0 5px rgba(91, 214, 160, .15);}
.sidebar-file {
    margin-top: 18px; padding: 14px; border-radius: 15px;
    background: rgba(255, 255, 255, .06); border: 1px solid rgba(255, 255, 255, .10);
}
.sidebar-label {font-size: .60rem; letter-spacing: .13em; font-weight: 800; color: rgba(255, 255, 255, .42);}
.sidebar-name {font-size: .79rem; font-weight: 700; color: #fff; margin-top: 6px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;}
.sidebar-meta {font-size: .68rem; color: rgba(255, 255, 255, .55); margin-top: 4px;}
[data-testid="stSidebar"] .stButton > button {
    background: rgba(255, 255, 255, .09) !important; color: #fff !important;
    border: 1px solid rgba(255, 255, 255, .14) !important; border-radius: 12px !important;
    min-height: 42px; box-shadow: none !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    max-width: 100% !important;
    perspective: none;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color: rgba(255, 255, 255, .92) !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] small {
    color: rgba(255, 255, 255, .55) !important;
}
[data-testid="stSidebar"] [data-testid="stAlert"] {
    background: rgba(255, 255, 255, .07) !important;
    border: 1px solid rgba(243, 226, 197, .25) !important;
    color: #F3E2C5 !important;
}

/* ---------- Sidebar : contrôles formulaires sur fond sombre ---------- */
[data-testid="stSidebar"] .stTextInput input,
[data-testid="stSidebar"] textarea,
[data-testid="stSidebar"] [data-baseweb="input"] input,
[data-testid="stSidebar"] [data-baseweb="input"] textarea {
    background: rgba(255, 255, 255, .08) !important;
    color: #F7F1E6 !important;
    caret-color: #F3E2C5 !important;
    border: 1px solid rgba(243, 226, 197, .30) !important;
    border-radius: 10px !important;
}
[data-testid="stSidebar"] .stTextInput input::placeholder,
[data-testid="stSidebar"] textarea::placeholder {
    color: rgba(247, 241, 230, .45) !important;
}
[data-testid="stSidebar"] .stTextInput input:focus,
[data-testid="stSidebar"] textarea:focus {
    border-color: var(--azure) !important;
    box-shadow: 0 0 0 2px rgba(200, 160, 104, .30) !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: rgba(255, 255, 255, .08) !important;
    color: #F7F1E6 !important;
    border: 1px solid rgba(243, 226, 197, .30) !important;
    border-radius: 10px !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] svg {
    color: #D9BC8A !important;
    fill: #D9BC8A !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] {
    background: rgba(255, 255, 255, .05) !important;
    border: 1px solid rgba(243, 226, 197, .18) !important;
    border-radius: 14px !important;
    overflow: hidden;
}
[data-testid="stSidebar"] [data-testid="stExpander"] details {
    background: transparent !important;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary,
[data-testid="stSidebar"] [data-testid="stExpander"] summary p,
[data-testid="stSidebar"] [data-testid="stExpander"] summary span {
    color: #F3E2C5 !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] label,
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stWidgetLabel"],
[data-testid="stSidebar"] [data-testid="stSlider"] p,
[data-testid="stSidebar"] [data-testid="stSlider"] span,
[data-testid="stSidebar"] [data-testid="stSlider"] div {
    color: rgba(247, 241, 230, .85) !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
    background: var(--azure) !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stSliderTrack"] {
    background: rgba(255, 255, 255, .18) !important;
}

/* ---------- Hero ---------- */
.hero {
    position: relative; overflow: hidden; border-radius: 28px;
    padding: 38px 46px 90px; min-height: 240px;
    background:
        radial-gradient(90% 140% at 100% 0%, rgba(216, 180, 120, .45) 0%, transparent 55%),
        linear-gradient(120deg, #241b10 0%, #5c4326 55%, #9a7b4f 100%);
    border: 1px solid rgba(243, 226, 197, .25);
    box-shadow: 0 26px 64px rgba(36, 27, 16, .30), inset 0 1px 0 rgba(255, 255, 255, .14);
    animation: riseIn .8s ease backwards;
    margin-bottom: 14px;
}
.hero::before {
    content: ""; position: absolute; left: -10%; right: -10%; bottom: -80px; height: 160px;
    background:
        radial-gradient(120% 100% at 20% 100%, rgba(216, 180, 120, .55), transparent 60%),
        radial-gradient(120% 100% at 80% 100%, rgba(243, 226, 197, .40), transparent 62%);
    animation: auroraDrift 12s ease-in-out infinite alternate;
}
.hero::after {
    content: ""; position: absolute; width: 380px; height: 380px; border-radius: 50%;
    right: -120px; top: -190px;
    background: radial-gradient(circle, rgba(255, 255, 255, .22), transparent 68%);
}
.hero-kicker {
    position: relative; z-index: 2;
    color: var(--sand); font-size: .66rem; font-weight: 850; letter-spacing: .16em;
    display: inline-flex; align-items: center; gap: 12px;
}
.hero-kicker::before {
    content: ""; width: 30px; height: 2px; border-radius: 2px;
    background: linear-gradient(90deg, var(--sand), transparent);
}
.hero h1 {
    position: relative; z-index: 2; color: #fff; max-width: 920px;
    font-size: clamp(1.9rem, 3.3vw, 2.9rem); line-height: 1.06;
    letter-spacing: -.05em; margin: 12px 0 0;
}
.hero h1 span {
    background: linear-gradient(90deg, #F3E2C5 0%, #FFFFFF 45%, #F3E2C5 90%);
    background-size: 200% auto;
    -webkit-background-clip: text; background-clip: text;
    color: transparent; -webkit-text-fill-color: transparent;
    animation: sandShine 5s linear infinite;
}
.hero p {
    position: relative; z-index: 2; max-width: 760px;
    color: rgba(255, 255, 255, .80); line-height: 1.6; font-size: .9rem; margin: 12px 0 0;
}
.hero-visual {
    position: absolute; z-index: 3; right: 26px; top: 50%;
    transform: translateY(-50%);
    width: 250px; height: 240px; pointer-events: none;
}
.hero-visual img {width: 100%; height: 100%; display: block; object-fit: contain;}
.hero-bubble {
    position: absolute; left: -110px; top: 40px; z-index: 4;
    background: #fff; color: var(--navy); font-size: .76rem; font-weight: 800;
    padding: 8px 15px; border-radius: 15px 15px 15px 4px;
    box-shadow: 0 12px 28px rgba(0, 0, 0, .22);
    animation: robotBubble 6s ease-in-out infinite;
    white-space: nowrap;
}
@keyframes robotBubble {
    0%, 8% {opacity: 0; transform: translateY(6px) scale(.9)}
    16%, 70% {opacity: 1; transform: none}
    82%, 100% {opacity: 0; transform: translateY(-4px) scale(.95)}
}
.hero-waves {
    position: absolute; left: 0; right: 0; bottom: 0; z-index: 1;
    width: 100%; height: 86px; display: block; pointer-events: none;
}
@media (prefers-reduced-motion: reduce) {
    .hero-bubble {animation: none; opacity: 1;}
}

/* ---------- Upload 3D animé ---------- */
@property --angle {
    syntax: '<angle>';
    initial-value: 0deg;
    inherits: false;
}
@keyframes riseIn {from {opacity: 0; transform: translateY(18px);} to {opacity: 1; transform: translateY(0);}}
@keyframes sandShine {from {background-position: 0% center;} to {background-position: 200% center;}}
@keyframes auroraDrift {from {transform: translateX(-5%);} to {transform: translateX(5%);}}
@keyframes btnSweep {0%, 60% {left: -60%;} 100% {left: 130%;}}

::selection {background: var(--sand); color: var(--navy);}
::-webkit-scrollbar {width: 11px; height: 11px;}
::-webkit-scrollbar-track {background: var(--sand-soft);}
::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, var(--azure), var(--blue-800));
    border-radius: 10px; border: 2px solid var(--sand-soft);
}

.cube-scene {
    position: relative; width: 46px; height: 46px;
    margin: 0 auto 14px; perspective: 420px;
    animation: cubeFloat 3.4s ease-in-out infinite;
}
.cube-scene::after {
    content: ""; position: absolute; left: 50%; bottom: -16px;
    width: 40px; height: 8px; margin-left: -20px; border-radius: 50%;
    background: radial-gradient(closest-side, rgba(58, 44, 23, .30), transparent);
    animation: cubeShadow 3.4s ease-in-out infinite;
}
.cube {position: relative; width: 100%; height: 100%; transform-style: preserve-3d; animation: cubeSpin 9s linear infinite;}
.cube .face {
    position: absolute; inset: 0;
    display: flex; align-items: center; justify-content: center;
    border: 1.5px solid rgba(216, 180, 120, .95);
    background: linear-gradient(135deg, rgba(159, 122, 71, .92), rgba(58, 44, 23, .95));
    box-shadow: inset 0 0 16px rgba(216, 180, 120, .40);
    color: #F3E2C5; font-size: 1.15rem; font-weight: 800;
    border-radius: 6px;
}
.cube .f1 {transform: rotateY(0deg)   translateZ(23px);}
.cube .f2 {transform: rotateY(90deg)  translateZ(23px);}
.cube .f3 {transform: rotateY(180deg) translateZ(23px);}
.cube .f4 {transform: rotateY(-90deg) translateZ(23px);}
.cube .f5 {transform: rotateX(90deg)  translateZ(23px);}
.cube .f6 {transform: rotateX(-90deg) translateZ(23px);}
@keyframes cubeSpin {from {transform: rotateX(-22deg) rotateY(0deg);} to {transform: rotateX(-22deg) rotateY(360deg);}}
@keyframes cubeFloat {0%, 100% {transform: translateY(0);} 50% {transform: translateY(-6px);}}
@keyframes cubeShadow {0%, 100% {transform: scale(1); opacity: 1;} 50% {transform: scale(.78); opacity: .6;}}

.single-upload-heading {max-width: 640px; margin: 14px auto 10px; text-align: center;}
.single-upload-title {color: var(--navy); font-size: 1.15rem; font-weight: 840; letter-spacing: -.025em;}
.single-upload-sub {max-width: 560px; margin: 5px auto 0; color: var(--muted); font-size: .78rem; line-height: 1.5;}

[data-testid="stFileUploader"] {
    width: 100% !important; max-width: 640px !important;
    margin: 0 auto 16px !important; perspective: 1000px;
}
[data-testid="stFileUploader"] > label {display: none !important;}

section[data-testid="stFileUploaderDropzone"],
[data-testid="stFileUploaderDropzone"] {
    min-height: 150px !important; padding: 20px 24px !important;
    border-radius: 22px !important; border: 2px solid transparent !important;
    background:
        linear-gradient(rgba(255, 253, 248, .96), rgba(251, 244, 230, .96)) padding-box,
        conic-gradient(from var(--angle), #3a2c17, #c8a068, #d9bc8a, #9a7b4f, #3a2c17) border-box !important;
    animation: borderSpin 7s linear infinite;
    box-shadow:
        0 1px 0 rgba(255, 255, 255, .9) inset,
        0 18px 40px rgba(58, 44, 23, .14),
        0 6px 0 rgba(159, 122, 71, .12) !important;
    display: flex !important; flex-direction: column !important;
    align-items: center !important; justify-content: center !important;
    gap: 10px !important; text-align: center !important;
    transform-style: preserve-3d;
    transition: transform .35s cubic-bezier(.2, .8, .2, 1), box-shadow .35s ease !important;
}
@keyframes borderSpin {to {--angle: 360deg;}}
[data-testid="stFileUploaderDropzone"]:hover {
    transform: rotateX(5deg) translateY(-5px) !important;
    box-shadow:
        0 1px 0 rgba(255, 255, 255, .9) inset,
        0 30px 56px rgba(58, 44, 23, .22),
        0 8px 0 rgba(159, 122, 71, .16) !important;
}
[data-testid="stFileUploaderDropzone"] > div,
[data-testid="stFileUploaderDropzoneInstructions"] {
    width: 100% !important; display: flex !important; flex-direction: column !important;
    align-items: center !important; justify-content: center !important;
    text-align: center !important; gap: 2px !important; margin: 0 auto !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] span {
    color: var(--navy) !important; font-weight: 750 !important; font-size: 0 !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] span::after {
    content: "Glissez-déposez votre fichier ici";
    font-size: .92rem; color: var(--navy);
}
[data-testid="stFileUploaderDropzoneInstructions"] small {
    color: var(--muted) !important; font-size: 0 !important;
}
[data-testid="stFileUploaderDropzoneInstructions"] small::after {
    content: "__UPLOAD_FORMATS__";
    font-size: .74rem; color: var(--muted);
}
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stFileUploaderDropzone"] [data-testid="stBaseButton-secondary"] {
    order: -1 !important; align-self: center !important; margin: 0 auto !important;
    min-width: 170px !important; min-height: 44px !important; border-radius: 13px !important;
    background: linear-gradient(180deg, #b08d57 0%, var(--blue) 45%, var(--navy) 100%) !important;
    color: #fff !important; border: 1px solid rgba(255, 255, 255, .28) !important;
    font-weight: 780 !important;
    box-shadow:
        0 5px 0 #4a3a24,
        0 14px 24px rgba(58, 44, 23, .30),
        inset 0 1px 0 rgba(255, 255, 255, .35) !important;
    transition: transform .15s ease, box-shadow .15s ease, background .2s ease !important;
    animation: btnPulse 2.8s ease-in-out infinite;
}
@keyframes btnPulse {0%, 100% {filter: brightness(1);} 50% {filter: brightness(1.12);}}
[data-testid="stFileUploaderDropzone"] button:hover {
    transform: translateY(-2px) !important;
    background: linear-gradient(180deg, #d9bc8a 0%, #b08d57 45%, var(--blue) 100%) !important;
    box-shadow:
        0 7px 0 #4a3a24,
        0 18px 28px rgba(58, 44, 23, .34),
        inset 0 1px 0 rgba(255, 255, 255, .4) !important;
}
[data-testid="stFileUploaderDropzone"] button:active {
    transform: translateY(4px) !important;
    box-shadow:
        0 1px 0 #4a3a24,
        0 6px 12px rgba(58, 44, 23, .30),
        inset 0 1px 0 rgba(255, 255, 255, .3) !important;
}
[data-testid="stFileUploaderFile"] {
    max-width: 640px !important;
    margin-left: auto !important; margin-right: auto !important;
}

/* État « fichier chargé » */
[data-testid="stFileUploader"]:has(:is([data-testid="stFileChip"], [data-testid="stFileChips"], [data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFileList"], [data-testid="stFileChipDeleteBtn"], [data-testid="stFileUploaderDeleteBtn"])) [data-testid="stFileUploaderDropzone"] {
    min-height: 0 !important; padding: 12px 16px !important;
    flex-direction: row !important; flex-wrap: wrap !important;
    justify-content: center !important; align-items: center !important; gap: 12px !important;
    animation: none !important; transform: none !important;
    border: 2px solid rgba(217, 188, 138, .85) !important;
    background: linear-gradient(#FFFEFB, #FBF4E6) !important;
    box-shadow: 0 10px 26px rgba(58, 44, 23, .10) !important;
}
[data-testid="stFileUploader"]:has(:is([data-testid="stFileChip"], [data-testid="stFileChips"], [data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFileList"], [data-testid="stFileChipDeleteBtn"], [data-testid="stFileUploaderDeleteBtn"])) [data-testid="stFileUploaderDropzone"]:hover {transform: none !important;}
[data-testid="stFileUploader"]:has(:is([data-testid="stFileChip"], [data-testid="stFileChips"], [data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFileList"], [data-testid="stFileChipDeleteBtn"], [data-testid="stFileUploaderDeleteBtn"])) [data-testid="stFileUploaderDropzone"] > div {
    width: auto !important; flex-direction: row !important;
}
[data-testid="stFileUploader"]:has(:is([data-testid="stFileChip"], [data-testid="stFileChips"], [data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFileList"], [data-testid="stFileChipDeleteBtn"], [data-testid="stFileUploaderDeleteBtn"])) [data-testid="stFileUploaderDropzoneInstructions"] {display: none !important;}
[data-testid="stFileUploader"]:has(:is([data-testid="stFileChip"], [data-testid="stFileChips"], [data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFileList"], [data-testid="stFileChipDeleteBtn"], [data-testid="stFileUploaderDeleteBtn"])) button,
[data-testid="stFileUploader"]:has(:is([data-testid="stFileChip"], [data-testid="stFileChips"], [data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFileList"], [data-testid="stFileChipDeleteBtn"], [data-testid="stFileUploaderDeleteBtn"])) [data-testid="stFileUploaderDropzone"] button,
[data-testid="stFileUploader"]:has(:is([data-testid="stFileChip"], [data-testid="stFileChips"], [data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFileList"], [data-testid="stFileChipDeleteBtn"], [data-testid="stFileUploaderDeleteBtn"])) [data-testid="stBaseButton-secondary"],
[data-testid="stFileUploader"] [data-testid="stFileChipDeleteBtn"],
[data-testid="stFileUploader"] [data-testid="stFileChipDeleteBtn"] button,
[data-testid="stFileUploader"] [data-testid="stFileUploaderDeleteBtn"] button {
    order: 0 !important; min-width: 0 !important; width: 36px !important; height: 36px !important;
    min-height: 36px !important; padding: 0 !important; margin: 0 !important;
    flex: 0 0 36px !important; border-radius: 10px !important;
    background: rgba(58, 44, 23, .07) !important; color: var(--navy) !important;
    border: 1px solid rgba(58, 44, 23, .14) !important;
    box-shadow: none !important; animation: none !important; filter: none !important; transform: none !important;
}
[data-testid="stFileUploader"]:has(:is([data-testid="stFileChip"], [data-testid="stFileChips"], [data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFileList"], [data-testid="stFileChipDeleteBtn"], [data-testid="stFileUploaderDeleteBtn"])) button:hover,
[data-testid="stFileUploader"] [data-testid="stFileChipDeleteBtn"] button:hover {
    background: var(--sand) !important; border-color: var(--sand-deep) !important;
    transform: none !important; box-shadow: none !important;
}
[data-testid="stFileUploader"]:has(:is([data-testid="stFileChip"], [data-testid="stFileChips"], [data-testid="stFileUploaderFile"], [data-testid="stFileUploaderFileList"], [data-testid="stFileChipDeleteBtn"], [data-testid="stFileUploaderDeleteBtn"])) button svg {
    color: var(--navy) !important; fill: currentColor !important;
    width: 16px !important; height: 16px !important;
}
[data-testid="stFileChip"], [data-testid="stFileChips"], [data-testid="stFileUploaderFile"] {
    background: transparent !important; max-width: 100% !important; width: auto !important;
    margin: 0 !important; align-items: center !important;
}
[data-testid="stFileChipName"], [data-testid="stFileUploaderFileName"] {
    color: var(--navy) !important; font-weight: 700 !important;
    overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 260px;
}
[data-testid="stFileChip"] small, [data-testid="stFileUploaderFile"] small {color: var(--muted) !important;}
[data-testid="stFileUploaderFile"] [data-testid="stFileChipIcon"],
[data-testid="stFileUploaderFile"] > div:first-child > div:first-child {
    background: linear-gradient(135deg, var(--blue-800), var(--navy)) !important;
    color: #fff !important; border-radius: 10px !important;
}

/* ---------- Sections ---------- */
.workflow {display: flex; gap: 14px; align-items: center; justify-content: center; flex-wrap: wrap; margin: 34px 0 10px;}
.step {
    padding: 13px 24px; border-radius: 999px;
    background: linear-gradient(180deg, #FFFFFF, var(--sand-soft));
    border: 1px solid rgba(217, 188, 138, .75);
    color: var(--navy); font-size: .9rem; font-weight: 780;
    box-shadow: 0 8px 22px rgba(58, 44, 23, .08);
    transition: transform .25s ease, box-shadow .25s ease;
    animation: riseIn .6s ease backwards;
}
.arrow {color: var(--azure); font-size: 1.35rem; font-weight: 700; display: inline-block; animation: nudge 1.8s ease-in-out infinite;}
@keyframes nudge {0%, 100% {transform: translateX(0);} 50% {transform: translateX(5px);}}
.section {margin: 34px 0 17px; animation: riseIn .6s ease backwards;}
.section-kicker {
    color: var(--blue-800); font-size: .64rem; font-weight: 850;
    letter-spacing: .15em; text-transform: uppercase; margin-bottom: 5px;
    display: inline-flex; align-items: center; gap: 10px;
}
.section-kicker::before {
    content: ""; width: 28px; height: 3px; border-radius: 3px;
    background: linear-gradient(90deg, var(--blue-800), var(--sand-deep));
}
.section-title {
    font-size: 1.48rem; line-height: 1.2; font-weight: 820; letter-spacing: -.035em;
    background: linear-gradient(90deg, var(--navy-900), var(--blue-600));
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent; color: transparent;
}
.section-sub {max-width: 850px; margin-top: 7px; color: var(--muted); font-size: .83rem; line-height: 1.55;}

/* ---------- Cartes métriques 3D ---------- */
.metrics-grid {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin-bottom: 18px; perspective: 1100px;}
.metric-card {
    position: relative; overflow: hidden;
    background: linear-gradient(180deg, #FFFFFF, var(--sand-soft));
    border: 1px solid rgba(217, 188, 138, .60);
    padding: 19px; border-radius: 18px; box-shadow: var(--shadow);
    transition: transform .3s cubic-bezier(.2, .8, .2, 1), box-shadow .3s ease;
    animation: riseIn .7s ease backwards;
}
.metric-card::before {
    content: ""; position: absolute; left: 0; right: 0; top: 0; height: 4px;
    background: linear-gradient(90deg, var(--blue-800), var(--azure), var(--sand-deep));
}
.metric-card:hover {transform: rotateX(6deg) translateY(-7px); box-shadow: 0 26px 46px rgba(58, 44, 23, .18);}
.metric-label {font-size: .61rem; letter-spacing: .1em; color: var(--muted); font-weight: 820; text-transform: uppercase;}
.metric-value {
    font-size: 1.64rem; font-weight: 830; margin-top: 5px;
    background: linear-gradient(90deg, var(--navy-900), var(--blue-600));
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent; color: transparent;
}

/* ---------- Boutons ---------- */
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
    position: relative; overflow: hidden;
    background: linear-gradient(135deg, var(--blue-800), var(--navy)) !important;
    color: #fff !important; border: 0 !important; border-radius: 13px !important;
    min-height: 49px !important; font-weight: 760 !important;
    box-shadow: 0 12px 26px rgba(127, 99, 62, .26) !important;
    transition: transform .18s ease, box-shadow .18s ease, background .18s ease !important;
}
.stButton > button[kind="primary"]::after,
.stButton > button[data-testid="stBaseButton-primary"]::after {
    content: ""; position: absolute; top: 0; left: -60%;
    width: 40%; height: 100%; pointer-events: none;
    background: linear-gradient(100deg, transparent, rgba(243, 226, 197, .60), transparent);
    transform: skewX(-20deg);
    animation: btnSweep 3.6s ease-in-out infinite;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
    background: linear-gradient(135deg, var(--azure), var(--blue)) !important;
    transform: translateY(-2px);
    box-shadow: 0 16px 32px rgba(127, 99, 62, .32) !important;
}
.stButton > button[kind="primary"]:disabled {
    background: rgba(58, 44, 23, .18) !important;
    box-shadow: none !important; color: rgba(255, 255, 255, .8) !important;
}
.stButton > button[kind="secondary"],
.stButton > button[data-testid="stBaseButton-secondary"] {
    border-radius: 13px !important; border: 1px solid var(--line) !important;
    color: var(--navy) !important; background: rgba(255, 255, 255, .85) !important;
}
.stDownloadButton > button {
    border-radius: 13px !important; min-height: 46px !important; font-weight: 740 !important;
    border: 1px solid rgba(217, 188, 138, .9) !important;
    color: var(--blue-800) !important; background: rgba(255, 255, 255, .92) !important;
    transition: transform .2s ease, box-shadow .2s ease, background .2s ease !important;
}
.stDownloadButton > button:hover {
    background: var(--sand) !important; color: var(--navy) !important;
    border-color: var(--sand-deep) !important;
    transform: translateY(-3px);
    box-shadow: 0 14px 26px rgba(58, 44, 23, .14) !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid rgba(217, 188, 138, .60);
    border-radius: 17px; overflow: hidden;
    box-shadow: 0 14px 34px rgba(58, 44, 23, .08);
}
[data-testid="stExpander"] {
    border: 1px solid rgba(217, 188, 138, .60) !important;
    border-radius: 16px !important;
    background: linear-gradient(180deg, rgba(255, 255, 255, .88), rgba(251, 244, 230, .80)) !important;
}
[data-testid="stMetric"] {
    background: rgba(255, 255, 255, .85);
    border: 1px solid var(--line);
    border-top: 3px solid var(--blue);
    border-radius: 14px;
    padding: .9rem 1rem;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 8px; border-bottom: 1px solid rgba(217, 188, 138, .6);
    background: rgba(251, 244, 230, .7); border-radius: 8px 8px 0 0;
    padding: .35rem .45rem 0;
}
.stTabs [data-baseweb="tab"] {
    height: 44px; padding: 0 1rem; color: var(--muted);
    border-radius: 6px 6px 0 0; font-weight: 650;
}
.stTabs [aria-selected="true"] {
    background: var(--paper); color: var(--navy) !important;
    box-shadow: inset 0 -3px var(--azure);
}

@media (max-width: 900px) {
    .hero-visual {display: none;}
    .metrics-grid {grid-template-columns: repeat(2, minmax(0, 1fr));}
    .hero {padding: 32px 26px 96px; min-height: 0;}
    .arrow {display: none;}
    .step {padding: 10px 16px; font-size: .78rem;}
}
@media (max-width: 600px) {
    .metrics-grid {grid-template-columns: 1fr;}
}
@media (prefers-reduced-motion: reduce) {
    .hero, .hero::before, .hero h1 span, .step, .section, .metric-card,
    .stButton > button::after, .cube, .cube-scene, .cube-scene::after {animation: none !important;}
}
</style>
"""


# ── Helpers HTML ───────────────────────────────────────────────────────────

def inject(file_types: str = "200 Mo max · CSV, XLSX, XLS, PDF") -> None:
    """Injecte la feuille de style du thème (à appeler une fois, après set_page_config).

    ``file_types`` : formats affichés sous le dropzone (ex. "200 Mo max · PDF, DOCX, TXT").
    """
    st.markdown(CSS.replace("__UPLOAD_FORMATS__", file_types), unsafe_allow_html=True)


def _svg_img(svg: str, css_class: str = "") -> str:
    """Inline un SVG animé en <img> data-URI (st.html retire le SVG brut)."""
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img class="{css_class}" alt="" src="data:image/svg+xml;base64,{encoded}"/>'


def waves_svg() -> str:
    """Vagues décoratives bronze/sable en bas du hero."""
    return (
        '<svg class="hero-waves" viewBox="0 0 1440 86" preserveAspectRatio="none" '
        'xmlns="http://www.w3.org/2000/svg">'
        '<path d="M0 50 C240 10 480 90 720 50 C960 10 1200 90 1440 50 L1440 86 L0 86 Z" '
        'fill="rgba(243,226,197,.35)"/>'
        '<path d="M0 62 C240 30 480 96 720 62 C960 30 1200 96 1440 62 L1440 86 L0 86 Z" '
        'fill="rgba(216,180,120,.45)"/>'
        '<path d="M0 74 C240 52 480 96 720 74 C960 52 1200 96 1440 74 L1440 86 L0 86 Z" '
        'fill="rgba(154,123,79,.35)"/>'
        '</svg>'
    )


def brand(mark: str, title: str, sub: str = "") -> str:
    """Bloc marque pour le haut de la sidebar (à rendre via st.markdown dans st.sidebar)."""
    sub_html = f'<div class="brand-sub">{sub}</div>' if sub else ""
    return (
        '<div class="brand-wrap">'
        f'<div class="brand-mark">{mark}</div>'
        f'<div class="brand-title">{title}</div>{sub_html}'
        '</div>'
    )


def hero(kicker: str, title: str, subtitle: str = "",
         mascot: str = "", waves: bool = True,
         highlight: str = "") -> str:
    """Bannière hero dégradé bronze. ``mascot`` = HTML produit par mascot_html().

    ``highlight`` : partie du titre affichée en shimmer (ex. un mot clé).
    """
    title_html = title
    if highlight and highlight in title:
        title_html = title.replace(
            highlight, f'<span>{highlight}</span>', 1
        )
    sub_html = f'<p>{subtitle}</p>' if subtitle else ""
    visual_html = (
        f'<div class="hero-visual">{mascot}</div>' if mascot else ""
    )
    waves_html = waves_svg() if waves else ""
    return (
        f'<div class="hero">'
        f'<div class="hero-kicker">{kicker}</div>'
        f'<h1>{title_html}</h1>{sub_html}{visual_html}{waves_html}'
        f'</div>'
    )


def section(kicker: str, title: str, sub: str = "") -> str:
    """En-tête de section avec kicker + titre dégradé."""
    sub_html = f'<div class="section-sub">{sub}</div>' if sub else ""
    return (
        '<div class="section">'
        f'<div class="section-kicker">{kicker}</div>'
        f'<div class="section-title">{title}</div>{sub_html}'
        '</div>'
    )


def workflow(steps: list[str]) -> str:
    """Bandeau d'étapes : ['Import', 'Analyse', 'Résultats'] → pills + flèches."""
    items = []
    for i, step in enumerate(steps):
        items.append(f'<div class="step">{step}</div>')
        if i < len(steps) - 1:
            items.append('<div class="arrow">→</div>')
    return '<div class="workflow">' + "".join(items) + '</div>'


def upload_cube(label: str = "CSV") -> str:
    """Cube 3D animé au-dessus d'un file_uploader."""
    return (
        '<div class="single-upload-heading">'
        '<div class="cube-scene"><div class="cube">'
        '<div class="face f1"></div><div class="face f2"></div>'
        '<div class="face f3"></div><div class="face f4"></div>'
        '<div class="face f5"></div><div class="face f6"></div>'
        '</div></div>'
        f'<div class="single-upload-title">{label}</div>'
        '</div>'
    )


# ── Mascottes SVG animées (palette or/crème) ───────────────────────────────
# Chaque SVG réutilise le même langage visuel : glow, float, pulse,
# gradient bronze/or, sparkles sable — décliné par type de projet.

_DEFS = """
<defs>
  <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
    <feGaussianBlur stdDeviation="3.2" result="b"/>
    <feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
  </filter>
  <radialGradient id="aura" cx="50%" cy="48%" r="50%">
    <stop offset="0" stop-color="#D9BC8A" stop-opacity=".35"/>
    <stop offset="1" stop-color="#D9BC8A" stop-opacity="0"/>
  </radialGradient>
  <linearGradient id="metal" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#C8A068"/>
    <stop offset="1" stop-color="#7F633E"/>
  </linearGradient>
  <linearGradient id="metalDark" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#A97F56"/>
    <stop offset="1" stop-color="#4A3A24"/>
  </linearGradient>
  <linearGradient id="paper" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#FFFDF8"/>
    <stop offset="1" stop-color="#F3E2C5"/>
  </linearGradient>
  <linearGradient id="flame" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#FFFFFF"/>
    <stop offset=".35" stop-color="#F7D9A8"/>
    <stop offset="1" stop-color="#D9BC8A" stop-opacity="0"/>
  </linearGradient>
</defs>
<style>
  .float {animation: fl 3.2s ease-in-out infinite;}
  @keyframes fl {0%,100%{transform:translateY(0)} 50%{transform:translateY(-8px)}}
  .eye {transform-box:fill-box; transform-origin:center; animation: bl 4.5s infinite;}
  @keyframes bl {0%,92%,100%{transform:scaleY(1)} 95%{transform:scaleY(.08)}}
  .pulse {animation: pl 1.8s ease-in-out infinite;}
  .ld {animation: pl 2s ease-in-out infinite;}
  @keyframes pl {0%,100%{opacity:.45} 50%{opacity:1}}
  .spark {animation: sp 1.6s ease-out infinite;}
  @keyframes sp {0%{transform:translateY(0); opacity:.9} 100%{transform:translateY(40px); opacity:0}}
  .tw {transform-box:fill-box; transform-origin:center; animation: twk 2s ease-in-out infinite;}
  @keyframes twk {0%,100%{transform:scale(.2); opacity:0} 50%{transform:scale(1); opacity:1}}
  .spin {transform-box:fill-box; transform-origin:center; animation: spn 6s linear infinite;}
  .spin-rev {transform-box:fill-box; transform-origin:center; animation: spn 9s linear infinite reverse;}
  @keyframes spn {to{transform:rotate(360deg)}}
  .ecg {stroke-dasharray: 220; stroke-dashoffset: 220; animation: ecg 2.6s linear infinite;}
  @keyframes ecg {0%{stroke-dashoffset:220} 60%,100%{stroke-dashoffset:0}}
  .scan {animation: scan 3s ease-in-out infinite;}
  @keyframes scan {0%,100%{transform:translateY(0); opacity:.9} 50%{transform:translateY(46px); opacity:.5}}
  .bob {animation: bob 2.4s ease-in-out infinite;}
  @keyframes bob {0%,100%{transform:translateY(0)} 50%{transform:translateY(-6px)}}
  @media (prefers-reduced-motion: reduce) { * {animation:none !important;} }
</style>
"""


def _star(x: int, y: int, delay: float = 0) -> str:
    return (
        f'<g transform="translate({x},{y})"><path class="tw" style="animation-delay:{delay}s" '
        'd="M0 -8 L2.4 -2.4 L8 0 L2.4 2.4 L0 8 L-2.4 2.4 L-8 0 L-2.4 -2.4 Z" fill="#F3E2C5"/></g>'
    )


def _mascot_svg(kind: str) -> str:
    """SVG 320x310 décliné par type de projet."""
    aura = '<circle cx="160" cy="160" r="130" fill="url(#aura)"/>'

    if kind == "docs":
        # Documents flottants + loupe (RAG / analyse documentaire)
        pages = ""
        for i, (x, y, r, delay) in enumerate([(52, 210, -8, 0), (150, 190, 4, .5), (238, 216, -4, 1)]):
            pages += (
                f'<g class="float" style="animation-delay:{delay}s">'
                f'<g transform="translate({x},{y}) rotate({r})">'
                '<rect x="0" y="0" width="76" height="96" rx="10" fill="url(#paper)" stroke="#C8A068" stroke-width="2.5"/>'
                f'<rect x="12" y="14" width="52" height="8" rx="4" fill="#9A7B4F" opacity=".8"/>'
                '<rect x="12" y="30" width="52" height="5" rx="2.5" fill="#C8A068" opacity=".7"/>'
                '<rect x="12" y="42" width="40" height="5" rx="2.5" fill="#C8A068" opacity=".7"/>'
                '<rect x="12" y="54" width="52" height="5" rx="2.5" fill="#C8A068" opacity=".55"/>'
                '<rect x="12" y="66" width="34" height="5" rx="2.5" fill="#C8A068" opacity=".55"/>'
                '<rect x="12" y="80" width="46" height="6" rx="3" fill="#9A7B4F" opacity=".5"/>'
                '</g></g>'
            )
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 310">{_DEFS}{aura}
{pages}
<g class="float" style="animation-delay:.3s">
  <circle cx="238" cy="120" r="34" fill="rgba(255,253,248,.85)" stroke="#7F633E" stroke-width="6" filter="url(#glow)"/>
  <line x1="262" y1="142" x2="288" y2="168" stroke="#7F633E" stroke-width="9" stroke-linecap="round" filter="url(#glow)"/>
  <circle cx="238" cy="120" r="22" fill="none" stroke="#C8A068" stroke-width="2" opacity=".6"/>
</g>
{_star(40, 120, 0)}{_star(280, 80, .7)}{_star(292, 200, 1.3)}
</svg>"""

    if kind == "heart":
        # Cœur + ligne ECG (cardiologie / risque)
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 310">{_DEFS}{aura}
<g class="float">
  <path d="M160 250 C60 190 40 120 95 95 C130 78 152 95 160 118 C168 95 190 78 225 95 C280 120 260 190 160 250 Z"
        fill="url(#metalDark)" stroke="#C8A068" stroke-width="3" filter="url(#glow)"/>
  <path class="ecg" d="M95 160 L125 160 L140 128 L155 196 L170 140 L185 160 L225 160"
        fill="none" stroke="#F3E2C5" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" filter="url(#glow)"/>
</g>
<g class="pulse"><circle cx="160" cy="60" r="7" fill="#F3E2C5" filter="url(#glow)"/></g>
<line x1="160" y1="72" x2="160" y2="86" stroke="#C8A068" stroke-width="3" stroke-linecap="round"/>
{_star(52, 90, 0)}{_star(272, 110, .8)}{_star(60, 230, 1.4)}
</svg>"""

    if kind == "gear":
        # Engrenages + barres de croissance (AutoML)
        def gear_teeth(r: int, n: int, size: int, fill: str) -> str:
            return "".join(
                f'<rect x="{-size // 2}" y="{-r - size}" width="{size}" height="{size}" rx="4" '
                f'fill="{fill}" transform="rotate({a})"/>'
                for a in range(0, 360, 360 // n)
            )

        big = (
            gear_teeth(52, 8, 16, "url(#metal)")
            + '<circle r="52" fill="url(#metalDark)" stroke="#F3E2C5" stroke-width="3" filter="url(#glow)"/>'
            + '<circle r="20" fill="#241B10" stroke="#C8A068" stroke-width="3"/>'
        )
        small = (
            gear_teeth(34, 6, 13, "url(#metal)")
            + '<circle r="34" fill="url(#metal)" stroke="#F3E2C5" stroke-width="3" filter="url(#glow)"/>'
            + '<circle r="12" fill="#241B10" stroke="#C8A068" stroke-width="3"/>'
        )
        bars = "".join(
            f'<rect x="{236 + i * 16}" y="{252 - i * 20}" width="10" height="{20 + i * 20}" rx="4" '
            f'fill="url(#paper)" stroke="#C8A068" stroke-width="1.5"/>'
            for i in range(4)
        )
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 310">{_DEFS}{aura}
<g transform="translate(118,128)"><g class="spin-rev">{big}</g></g>
<g transform="translate(216,196)"><g class="spin">{small}</g></g>
<g class="float" style="animation-delay:.4s">{bars}</g>
{_star(60, 70, .3)}{_star(280, 60, 1.0)}
</svg>"""

    if kind == "chart":
        # Courbe ascendante + bouclier (finance / risk engine)
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 310">{_DEFS}{aura}
<g class="float">
  <path d="M60 250 L110 205 L150 225 L205 160 L250 180 L285 105"
        fill="none" stroke="#C8A068" stroke-width="6" stroke-linecap="round" stroke-linejoin="round" filter="url(#glow)"/>
  <path d="M60 250 L110 205 L150 225 L205 160 L250 180 L285 105 L285 250 Z"
        fill="url(#metal)" opacity=".25"/>
  {''.join(f'<circle cx="{x}" cy="{y}" r="6" fill="#F3E2C5" stroke="#7F633E" stroke-width="2.5" class="pulse"/>' for x, y in [(110,205),(205,160),(285,105)])}
  <g class="spin" style="transform-origin:160px 120px">
    <path d="M160 60 L186 82 V120 L160 142 L134 120 V82 Z" fill="url(#metalDark)" stroke="#C8A068" stroke-width="3" filter="url(#glow)"/>
    <path d="M148 105 L157 114 L174 94" fill="none" stroke="#F3E2C5" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>
  </g>
</g>
{_star(50, 100, 0)}{_star(275, 220, .9)}{_star(90, 270, 1.5)}
</svg>"""

    if kind == "sensor":
        # Nœud capteur + ondes (IoT / maintenance)
        waves = ""
        for i, (r, op, delay) in enumerate([(30, .8, 0), (52, .5, .5), (74, .28, 1.0)]):
            waves += f'<circle class="pulse" style="animation-delay:{delay}s" cx="160" cy="170" r="{r}" fill="none" stroke="#C8A068" stroke-width="3" opacity="{op}"/>'
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 310">{_DEFS}{aura}
{waves}
<g class="float" style="animation-delay:.2s">
  <rect x="118" y="140" width="84" height="64" rx="14" fill="url(#metalDark)" stroke="#F3E2C5" stroke-width="3" filter="url(#glow)"/>
  <circle cx="160" cy="164" r="14" fill="#241B10" stroke="#C8A068" stroke-width="3"/>
  <circle cx="160" cy="164" r="6" fill="#F3E2C5" class="pulse"/>
  <rect x="146" y="196" width="28" height="6" rx="3" fill="#C8A068"/>
  <line x1="160" y1="140" x2="160" y2="118" stroke="#C8A068" stroke-width="4" stroke-linecap="round"/>
  <circle cx="160" cy="112" r="7" fill="#F3E2C5" class="pulse" filter="url(#glow)"/>
</g>
<g class="bob" style="animation-delay:.5s">
  {''.join(f'<rect x="{56+i*22}" y="{236-i*10}" width="14" height="{26+i*10}" rx="5" fill="url(#paper)" stroke="#C8A068" stroke-width="1.5"/>' for i in range(4))}
</g>
{_star(60, 80, .4)}{_star(268, 90, 1.1)}{_star(240, 250, 1.6)}
</svg>"""

    if kind == "face":
        # Tête + coins de scan (reconnaissance faciale)
        corners = ""
        for x, y, sx, up in [(78, 90, 1, 24), (228, 90, -1, 24), (78, 240, 1, -24), (228, 240, -1, -24)]:
            corners += (
                f'<path d="M{x} {y + up} L{x} {y} L{x + 24 * sx} {y}" '
                'stroke="#F3E2C5" stroke-width="6" fill="none" stroke-linecap="round"/>'
            )
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 310">{_DEFS}{aura}
<g class="float">
  <ellipse cx="160" cy="170" rx="62" ry="72" fill="url(#metalDark)" stroke="#C8A068" stroke-width="3" filter="url(#glow)"/>
  <ellipse cx="137" cy="152" rx="11" ry="13" fill="#F3E2C5" class="eye" filter="url(#glow)"/>
  <ellipse cx="183" cy="152" rx="11" ry="13" fill="#F3E2C5" class="eye" filter="url(#glow)"/>
  <path d="M146 196 Q160 208 174 196" stroke="#F3E2C5" stroke-width="4" fill="none" stroke-linecap="round"/>
  <rect x="118" y="222" width="84" height="10" rx="5" fill="#C8A068" opacity=".7"/>
  <rect x="132" y="238" width="56" height="8" rx="4" fill="#C8A068" opacity=".45"/>
</g>
<g class="scan">
  <rect x="70" y="70" width="180" height="180" rx="18" fill="none" stroke="#F3E2C5" stroke-width="4" opacity=".85"/>
  <line x1="70" y1="160" x2="250" y2="160" stroke="#F3E2C5" stroke-width="2" opacity=".5"/>
</g>
{corners}
{_star(52, 120, 0)}{_star(274, 130, .8)}{_star(60, 250, 1.4)}
</svg>"""

    # Défaut : orbe + sparkles (projet générique)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 310">{_DEFS}{aura}
<g class="float">
  <circle cx="160" cy="160" r="62" fill="url(#metal)" stroke="#F3E2C5" stroke-width="3" filter="url(#glow)"/>
  <circle cx="160" cy="160" r="40" fill="none" stroke="#FFFDF8" stroke-width="2" opacity=".5"/>
  <circle cx="160" cy="160" r="16" fill="#241B10" class="pulse"/>
</g>
{_star(70, 90, 0)}{_star(250, 80, .7)}{_star(280, 200, 1.2)}{_star(50, 210, 1.7)}
</svg>"""


def mascot_html(kind: str = "default", bubble: str = "") -> str:
    """Mascotte SVG animée pour le hero. ``kind`` : docs, heart, gear, chart, sensor, face, default."""
    bubble_html = f'<div class="hero-bubble">{bubble}</div>' if bubble else ""
    return (
        '<div class="hero-visual">'
        f'{bubble_html}{_svg_img(_mascot_svg(kind))}'
        '</div>'
    )
