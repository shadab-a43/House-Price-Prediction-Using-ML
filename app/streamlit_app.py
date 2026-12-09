
from pathlib import Path
import sys
import html

import streamlit as st

# --------------------------------------------------
# PROJECT AND MODEL
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import predict_price


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Property AI | Smart Price Predictor",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# DEFAULT FORM VALUES
# --------------------------------------------------

DEFAULTS = {
    "city": "Mumbai",
    "locality": "Andheri",
    "property_type": "Apartment",
    "bhk": 3,
    "size": 1500,
    "year_built": 2018,
    "furnishing": "Furnished",
    "parking": 1,
    "metro": 1.5,
    "school": 2.0,
    "hospital": 1.0,
    "location_rating": 8,
    "amenities": 7,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "prediction_inputs" not in st.session_state:
    st.session_state.prediction_inputs = None


def reset_form():
    for key, value in DEFAULTS.items():
        st.session_state[key] = value

    st.session_state.prediction_result = None
    st.session_state.prediction_inputs = None


def format_indian_number(number):
    whole, decimal = f"{float(number):.2f}".split(".")

    if len(whole) > 3:
        last_three = whole[-3:]
        remaining = whole[:-3]
        groups = []

        while remaining:
            groups.insert(0, remaining[-2:])
            remaining = remaining[:-2]

        whole = ",".join(groups + [last_three])

    return f"{whole}.{decimal}"


# --------------------------------------------------
# GLOBAL DESIGN SYSTEM
# --------------------------------------------------

st.html("""
<style>

/* ===== COLOR SYSTEM ===== */

:root {
    --navy: #172B4D;
    --navy-2: #243F65;
    --navy-3: #304F78;

    --sky: #A9C9F5;
    --sky-2: #C5D9F3;
    --sky-border: #91B0D8;

    --ice: #EAF1FA;
    --ice-card: #DCE8F7;
    --input: #F8FAFE;

    --white: #FFFFFF;
    --text: #172B4D;
    --muted: #58708F;

    --shadow:
        0 8px 24px rgba(23, 43, 77, .10);

    --shadow-hover:
        0 13px 30px rgba(23, 43, 77, .15);
}


/* ===== APP BACKGROUND ===== */

.stApp {
    background: var(--ice) !important;
    color: var(--text) !important;
}

/* Keep Streamlit header visible */

header[data-testid="stHeader"] {
    background: transparent !important;
    box-shadow: none !important;
    visibility: visible !important;
    opacity: 1 !important;
    z-index: 1000 !important;
}

/* Keep toolbar available */

[data-testid="stToolbar"] {
    visibility: visible !important;
    opacity: 1 !important;
}

/* Hide unnecessary decoration */

[data-testid="stDecoration"] {
    display: none !important;
}

[data-testid="stAppDeployButton"] {
    display: none !important;
}

[data-testid="stStatusWidget"] {
    display: none !important;
}

/* Keep sidebar controls visible */

[data-testid="stSidebarCollapse"],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarExpandButton"],
[data-testid="stSidebarCollapsedControl"] {
    visibility: visible !important;
    opacity: 1 !important;
}

[data-testid="collapsedControl"] {
    display: flex !important;
    z-index: 999999 !important;
}

[data-testid="collapsedControl"] button {
    visibility: visible !important;
    opacity: 1 !important;
}

[data-testid="stAppViewBlockContainer"] {
    padding-top: 0 !important;
}

.block-container {
    max-width: 1750px !important;
    padding: 1.5rem 2.4rem 3rem !important;
}


/* ===== SIDEBAR ===== */

[data-testid="stSidebar"] {
    background: var(--navy) !important;
    border-right: 1px solid #344F76 !important;
}

[data-testid="stSidebar"] > div {
    padding: 1.5rem 1.1rem !important;
}

.brand {
    padding: 16px 5px 28px;
}

.brand-icon {
    font-size: 48px;
    margin-bottom: 14px;
}

.brand-title {
    color: white;
    font-size: 29px;
    font-weight: 900;
    letter-spacing: -.8px;
}

.brand-subtitle {
    color: var(--sky);
    font-size: 12px;
    font-weight: 900;
    letter-spacing: 1.7px;
    margin-top: 7px;
}

.sidebar-divider {
    height: 1px;
    background: rgba(169, 201, 245, .28);
    margin: 12px 0 27px;
}

.sidebar-heading {
    color: var(--sky);
    font-size: 15px;
    font-weight: 900;
    margin-bottom: 10px;
}

.sidebar-description {
    color: #E0EAF8;
    font-size: 15px;
    line-height: 1.8;
}

.sidebar-card {
    background: #263F65;
    border: 1px solid #49658B;
    border-radius: 19px;
    padding: 19px;
    margin-top: 20px;
    box-shadow: 0 7px 18px rgba(0,0,0,.12);
}

.sidebar-card-title {
    color: var(--sky);
    font-size: 13px;
    font-weight: 900;
    letter-spacing: .8px;
    margin-bottom: 13px;
}

.sidebar-card-content {
    color: #F0F5FC;
    font-size: 14px;
    line-height: 2;
}

.sidebar-footer {
    color: #B8CCE7;
    font-size: 12px;
    line-height: 1.8;
    margin-top: 25px;
}


/* ===== HERO ===== */

.hero {
    position: relative;
    overflow: hidden;

    background: linear-gradient(
        120deg,
        #172B4D 0%,
        #243F65 100%
    );

    border: 1px solid #3D5B82;
    border-radius: 28px;

    padding: 43px 48px;
    margin-bottom: 36px;

    box-shadow:
        0 16px 36px rgba(23, 43, 77, .20);
}

.hero::after {
    content: "⌂";
    position: absolute;
    right: 48px;
    top: -45px;
    font-size: 220px;
    line-height: 1;
    color: #A9C9F5;
    opacity: .12;
    pointer-events: none;
}

.hero-tag {
    color: var(--sky);
    font-size: 12px;
    font-weight: 900;
    letter-spacing: 2px;
    margin-bottom: 17px;
}

.hero-title {
    color: white;
    font-size: clamp(35px, 4vw, 53px);
    font-weight: 900;
    line-height: 1.15;
    letter-spacing: -1.5px;
    max-width: 820px;
    margin-bottom: 17px;
}

.hero-description {
    color: #DCE9FA;
    font-size: 16px;
    line-height: 1.8;
    max-width: 780px;
}


/* ===== PAGE TITLE ===== */

.page-title {
    color: var(--navy);
    font-size: 30px;
    font-weight: 900;
    letter-spacing: -.7px;
    margin-bottom: 6px;
}

.page-description {
    color: var(--muted);
    font-size: 15px;
    margin-bottom: 25px;
}


/* ===== FORM SECTION CARDS ===== */

[data-testid="stVerticalBlockBorderWrapper"]:has(.section-heading) {
    background: var(--ice-card) !important;
    border: 1.5px solid #91A9CA !important;
    border-radius: 23px !important;
    padding: 20px !important;
    margin-bottom: 20px !important;

    box-shadow:
        0 8px 20px rgba(23, 43, 77, .11),
        0 2px 5px rgba(23, 43, 77, .05) !important;

    transition: all .2s ease;
}

[data-testid="stVerticalBlockBorderWrapper"]:has(.section-heading):hover {
    border-color: #789BCB !important;
    box-shadow: var(--shadow-hover) !important;
}


/* ===== SECTION HEADERS ===== */

.section-heading {
    display: flex;
    align-items: center;
    gap: 16px;

    background: #C5D9F3;
    border: 1px solid #9FBCE3;
    border-radius: 17px;

    padding: 18px 21px;
    margin-bottom: 22px;

    box-shadow:
        0 4px 12px rgba(23, 43, 77, .08);
}

.section-number {
    width: 47px;
    height: 47px;
    min-width: 47px;

    display: flex;
    align-items: center;
    justify-content: center;

    background: var(--navy);
    color: white;

    border-radius: 14px;

    font-size: 18px;
    font-weight: 900;
}

.section-title {
    color: var(--navy);
    font-size: 19px;
    font-weight: 900;
}

.section-description {
    color: #405D82;
    font-size: 13px;
    margin-top: 5px;
}


/* ===== INPUT LABELS ===== */

[data-testid="stWidgetLabel"] p {
    color: var(--navy) !important;
    font-size: 15px !important;
    font-weight: 800 !important;
}


/* ===== SELECT INPUTS ===== */

div[data-baseweb="select"] > div {
    background: var(--input) !important;
    border: 1.5px solid #B4C6DF !important;
    border-radius: 13px !important;
    min-height: 53px !important;

    box-shadow:
        0 3px 8px rgba(23, 43, 77, .06) !important;
}

div[data-baseweb="select"] span {
    color: var(--navy) !important;
    font-size: 16px !important;
}

div[data-baseweb="select"] > div:focus-within {
    border: 2px solid #648FCB !important;
    box-shadow:
        0 0 0 3px rgba(169, 201, 245, .35) !important;
}


/* ===== TEXT AND NUMBER INPUTS ===== */

div[data-baseweb="input"] > div {
    background: var(--input) !important;
    border: 1.5px solid #B4C6DF !important;
    border-radius: 13px !important;
    min-height: 53px !important;

    box-shadow:
        0 3px 8px rgba(23, 43, 77, .06) !important;
}

div[data-baseweb="input"] input {
    color: var(--navy) !important;
    font-size: 16px !important;
}

div[data-baseweb="input"] > div:focus-within {
    border: 2px solid #648FCB !important;
    box-shadow:
        0 0 0 3px rgba(169, 201, 245, .35) !important;
}

[data-testid="stNumberInput"] button {
    background: var(--sky-2) !important;
    color: var(--navy) !important;
    border-radius: 10px !important;
}


/* ===== DROPDOWN MENU ===== */

[data-baseweb="popover"] {
    border-radius: 14px !important;
    overflow: hidden !important;
}

[data-baseweb="popover"] ul {
    background: white !important;
}

[data-baseweb="popover"] li {
    color: var(--navy) !important;
    font-size: 15px !important;
}


/* ===== SUBMIT BUTTON ===== */

.stFormSubmitButton > button {
    min-height: 59px !important;
    border: 1px solid var(--navy) !important;
    border-radius: 15px !important;

    background: var(--navy) !important;
    color: white !important;

    font-size: 17px !important;
    font-weight: 900 !important;

    box-shadow:
        0 8px 18px rgba(23, 43, 77, .20) !important;

    transition: all .2s ease;
}

.stFormSubmitButton > button:hover {
    background: var(--navy-2) !important;
    transform: translateY(-2px);

    box-shadow:
        0 12px 25px rgba(23, 43, 77, .24) !important;
}


/* ===== RESULT CARD ===== */

.result-card {
    background: linear-gradient(
        120deg,
        #172B4D,
        #263F65
    );

    border: 1px solid #49658B;
    border-radius: 25px;
    padding: 34px;

    color: white;

    box-shadow:
        0 14px 30px rgba(23, 43, 77, .19);

    margin: 15px 0 26px;
}

.result-label {
    color: var(--sky);
    font-size: 13px;
    font-weight: 900;
    letter-spacing: 1.8px;
}

.result-price {
    color: white;
    font-size: clamp(32px, 5vw, 49px);
    font-weight: 900;
    letter-spacing: -1px;
    margin: 14px 0;
    overflow-wrap: anywhere;
}

.result-description {
    color: #DCE9FA;
    font-size: 14px;
    line-height: 1.7;
}


/* ===== SUMMARY CARDS ===== */

.summary-box {
    background: var(--input);
    border: 1px solid #B4C6DF;
    border-radius: 17px;

    padding: 19px;
    min-height: 94px;

    box-shadow:
        0 6px 16px rgba(23, 43, 77, .07);

    margin-bottom: 14px;
}

.summary-label {
    color: var(--muted);
    font-size: 12px;
    font-weight: 800;
    margin-bottom: 8px;
}

.summary-value {
    color: var(--navy);
    font-size: 16px;
    font-weight: 900;
    overflow-wrap: anywhere;
}


/* ===== EMPTY STATE ===== */

.empty-state {
    background: #DCE8F7;
    border: 1px solid #91A9CA;
    border-radius: 19px;

    padding: 24px;
    text-align: center;

    color: var(--navy);
    font-weight: 750;

    box-shadow: var(--shadow);
    margin-top: 20px;
}


/* ===== ALERTS ===== */

[data-testid="stAlert"] {
    border-radius: 15px !important;
}


/* ===== FOOTER ===== */

.footer {
    color: var(--muted);
    text-align: center;
    padding: 32px 10px 12px;
    font-size: 13px;
    line-height: 1.8;
}


/* ===== RESPONSIVE ===== */

@media(max-width: 768px) {
    .block-container {
        padding: 1rem !important;
    }

    .hero {
        padding: 27px !important;
        border-radius: 21px !important;
    }

    .hero-title {
        font-size: 32px !important;
    }

    [data-testid="stVerticalBlockBorderWrapper"]:has(.section-heading) {
        padding: 13px !important;
    }

    .section-heading {
        padding: 14px !important;
    }
}


/* ==================================================
   SIDEBAR COLLAPSE / EXPAND ARROWS
   BOTH << AND >> PURE BLACK + EXTRA BOLD
   ================================================== */

/* Target both sidebar controls */

[data-testid="stSidebarCollapse"] button,
[data-testid="collapsedControl"] button,
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarExpandButton"],
[data-testid="stSidebarCollapsedControl"] button {

    color: #000000 !important;
    background: #EAF1FA !important;

    border: 1px solid #91B0D8 !important;
    border-radius: 9px !important;

    opacity: 1 !important;
    visibility: visible !important;
}

/* Force SVG arrow color to black */

[data-testid="stSidebarCollapse"] svg,
[data-testid="collapsedControl"] svg,
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebarExpandButton"] svg,
[data-testid="stSidebarCollapsedControl"] svg {

    color: #000000 !important;
    stroke: #000000 !important;
    fill: none !important;

    stroke-width: 3.5px !important;
    opacity: 1 !important;
}

/* Force every SVG child/path to thick black */

[data-testid="stSidebarCollapse"] svg *,
[data-testid="collapsedControl"] svg *,
[data-testid="stSidebarCollapseButton"] svg *,
[data-testid="stSidebarExpandButton"] svg *,
[data-testid="stSidebarCollapsedControl"] svg * {

    color: #000000 !important;
    stroke: #000000 !important;
    fill: none !important;

    stroke-width: 3.5px !important;
    opacity: 1 !important;
}

/* Keep arrow buttons visible on hover and focus */

[data-testid="stSidebarCollapse"] button:hover,
[data-testid="collapsedControl"] button:hover,
[data-testid="stSidebarCollapseButton"]:hover,
[data-testid="stSidebarExpandButton"]:hover {

    background: #C5D9F3 !important;
    color: #000000 !important;
}

[data-testid="stSidebarCollapse"] button:focus,
[data-testid="collapsedControl"] button:focus,
[data-testid="stSidebarCollapseButton"]:focus,
[data-testid="stSidebarExpandButton"]:focus {

    outline: 2px solid #000000 !important;
    outline-offset: 2px !important;
}

</style>
""")


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.html("""
    <div class="brand">
        <div class="brand-icon">🏡</div>
        <div class="brand-title">Property AI</div>
        <div class="brand-subtitle">SMART PRICE PREDICTOR</div>
    </div>

    <div class="sidebar-divider"></div>

    <div class="sidebar-heading">✦ About</div>

    <div class="sidebar-description">
        A Machine Learning powered application
        for estimating residential property prices.
    </div>

    <div class="sidebar-card">
        <div class="sidebar-card-title">🧠 MODEL DETAILS</div>
        <div class="sidebar-card-content">
            <b>Algorithm</b><br>
            Gradient Boosting<br>
            <b>Input features</b><br>
            13 property features<br>
            <b>Dataset</b><br>
            5,000 records
        </div>
    </div>

    <div class="sidebar-card">
        <div class="sidebar-card-title">📋 HOW IT WORKS</div>
        <div class="sidebar-card-content">
            01 &nbsp; Enter property details<br>
            02 &nbsp; Submit the form<br>
            03 &nbsp; View estimated price
        </div>
    </div>

    <div class="sidebar-footer">
        Built with Python · Scikit-learn · Streamlit
    </div>
    """)


# --------------------------------------------------
# HERO
# --------------------------------------------------

st.html("""
<div class="hero">

    <div class="hero-tag">
        PROPERTY INTELLIGENCE PLATFORM
    </div>

    <div class="hero-title">
        Find the estimated value<br>
        of your property.
    </div>

    <div class="hero-description">
        Enter property details and discover a
        model-generated price estimate through
        intelligent property analysis.
    </div>

</div>
""")


# --------------------------------------------------
# FORM INTRODUCTION
# --------------------------------------------------

st.html("""
<div class="page-title">Property information</div>

<div class="page-description">
    Provide accurate details for a more meaningful model estimate.
</div>
""")


# --------------------------------------------------
# PROPERTY FORM
# --------------------------------------------------

with st.form("property_form", border=False):

    # ===== SECTION 01: LOCATION =====

    with st.container(border=True):

        st.html("""
        <div class="section-heading">
            <div class="section-number">01</div>
            <div>
                <div class="section-title">Location details</div>
                <div class="section-description">
                    Where is your property located?
                </div>
            </div>
        </div>
        """)

        col1, col2 = st.columns(2)

        with col1:
            city = st.selectbox(
                "City",
                [
                    "Bengaluru",
                    "Chandigarh",
                    "Delhi",
                    "Hyderabad",
                    "Mumbai",
                    "Pune",
                ],
                key="city",
            )

        with col2:
            locality = st.text_input(
                "Locality",
                key="locality",
                placeholder="Enter property locality",
            )


    # ===== SECTION 02: PROPERTY DETAILS =====

    with st.container(border=True):

        st.html("""
        <div class="section-heading">
            <div class="section-number">02</div>
            <div>
                <div class="section-title">Property details</div>
                <div class="section-description">
                    Configure the size and characteristics of your property.
                </div>
            </div>
        </div>
        """)

        col1, col2 = st.columns(2)

        with col1:

            property_type = st.selectbox(
                "Property type",
                [
                    "Apartment",
                    "Independent House",
                    "Builder Floor",
                    "Villa",
                    "Penthouse",
                ],
                key="property_type",
            )

            bhk = st.number_input(
                "Bedrooms (BHK)",
                min_value=1,
                max_value=5,
                step=1,
                key="bhk",
            )

            size = st.number_input(
                "Property size (sq. ft.)",
                min_value=1,
                max_value=50000,
                step=100,
                key="size",
            )

        with col2:

            year_built = st.number_input(
                "Year built",
                min_value=1900,
                max_value=2026,
                step=1,
                key="year_built",
            )

            furnishing = st.selectbox(
                "Furnishing status",
                [
                    "Unfurnished",
                    "Semi-Furnished",
                    "Furnished",
                ],
                key="furnishing",
            )

            parking = st.number_input(
                "Parking spaces",
                min_value=0,
                max_value=3,
                step=1,
                key="parking",
            )


    # ===== SECTION 03: FACILITIES =====

    with st.container(border=True):

        st.html("""
        <div class="section-heading">
            <div class="section-number">03</div>
            <div>
                <div class="section-title">
                    Nearby facilities & ratings
                </div>
                <div class="section-description">
                    Add distances and property location ratings.
                </div>
            </div>
        </div>
        """)

        col1, col2 = st.columns(2)

        with col1:

            metro = st.number_input(
                "Metro distance (km)",
                min_value=0.0,
                max_value=100.0,
                step=0.5,
                key="metro",
            )

            school = st.number_input(
                "School distance (km)",
                min_value=0.0,
                max_value=100.0,
                step=0.5,
                key="school",
            )

            hospital = st.number_input(
                "Hospital distance (km)",
                min_value=0.0,
                max_value=100.0,
                step=0.5,
                key="hospital",
            )

        with col2:

            location_rating = st.number_input(
                "Location rating (1–10)",
                min_value=1,
                max_value=10,
                step=1,
                key="location_rating",
            )

            amenities = st.number_input(
                "Amenities score (1–10)",
                min_value=1,
                max_value=10,
                step=1,
                key="amenities",
            )


    st.html('<div style="height:10px"></div>')

    submitted = st.form_submit_button(
        "Generate property price estimate  →",
        use_container_width=True,
    )


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if submitted:

    property_data = {
        "City": city,
        "Locality": locality.strip(),
        "Property_Type": property_type,
        "BHK": bhk,
        "Size_sqft": size,
        "Year_Built": year_built,
        "Furnishing_Status": furnishing,
        "Parking": parking,
        "Metro_Distance_km": metro,
        "School_Distance_km": school,
        "Hospital_Distance_km": hospital,
        "Location_Rating": location_rating,
        "Amenities_Score": amenities,
    }

    try:
        with st.spinner("Analyzing your property details..."):
            prediction = predict_price(property_data)

        st.session_state.prediction_result = prediction
        st.session_state.prediction_inputs = property_data

    except Exception as error:
        st.session_state.prediction_result = None
        st.session_state.prediction_inputs = None
        st.error(f"Prediction error: {error}")


# --------------------------------------------------
# RESULT
# --------------------------------------------------

if st.session_state.prediction_result is not None:

    result = st.session_state.prediction_result
    details = st.session_state.prediction_inputs

    st.html("""
    <div class="section-heading">
        <div class="section-number">04</div>
        <div>
            <div class="section-title">Your property estimate</div>
            <div class="section-description">
                Your model-generated result is ready.
            </div>
        </div>
    </div>
    """)

    st.html(f"""
    <div class="result-card">
        <div class="result-label">
            ESTIMATED PROPERTY PRICE
        </div>

        <div class="result-price">
            ₹{format_indian_number(result)}
        </div>

        <div class="result-description">
            Generated using your trained Gradient Boosting model.
        </div>
    </div>
    """)

    st.html("""
    <div class="page-title" style="font-size:23px">
        Property summary
    </div>
    """)

    summary = [
        ("Location", f"{details['Locality']}, {details['City']}"),
        ("Property type", details["Property_Type"]),
        ("Configuration", f"{details['BHK']} BHK"),
        ("Property size", f"{details['Size_sqft']:,.0f} sq. ft."),
        ("Year built", str(details["Year_Built"])),
        ("Furnishing", details["Furnishing_Status"]),
    ]

    columns = st.columns(3)

    for index, (label, value) in enumerate(summary):

        safe_label = html.escape(str(label))
        safe_value = html.escape(str(value))

        with columns[index % 3]:

            st.html(f"""
            <div class="summary-box">
                <div class="summary-label">{safe_label}</div>
                <div class="summary-value">{safe_value}</div>
            </div>
            """)

    st.warning(
        "The original dataset's currency and price unit are unverified. "
        "The ₹ symbol is an assumed display format only. "
        "This is an educational model estimate, not a verified market valuation."
    )

    st.button(
        "↻  Reset and predict another property",
        on_click=reset_form,
        use_container_width=True,
    )

else:

    st.html("""
    <div class="empty-state">
        Your estimated property price will appear here
        after you complete and submit the form.
    </div>
    """)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.html("""
<div class="footer">
    <p>Built with ❤️ by <strong>Shadab</strong></p>
    <p>House Price Prediction using Machine Learning</p>
    <small>© 2026 Shadab. All rights reserved.</small>
</div>
""")
