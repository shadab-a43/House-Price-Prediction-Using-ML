
from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import predict_price


st.set_page_config(
    page_title="Property AI | Price Predictor",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------
# DEFAULTS AND SESSION STATE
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
        last = whole[-3:]
        remaining = whole[:-3]
        groups = []

        while remaining:
            groups.insert(0, remaining[-2:])
            remaining = remaining[:-2]

        whole = ",".join(groups + [last])

    return f"{whole}.{decimal}"


# --------------------------------------------------
# GOOGLE-INSPIRED DESIGN SYSTEM
# --------------------------------------------------

st.markdown(
    """
    <style>
    :root {
        --blue: #4285F4;
        --red: #EA4335;
        --yellow: #FBBC05;
        --green: #34A853;
        --navy: #173B75;
        --ink: #172B4D;
    }

    html, body, [class*="css"] {
        font-family: "Segoe UI", Arial, sans-serif;
    }

    .stApp {
        background:
            linear-gradient(
                120deg,
                rgba(66,133,244,.16),
                rgba(234,67,53,.10) 35%,
                rgba(251,188,5,.13) 65%,
                rgba(52,168,83,.16)
            ),
            #EAF0FA;
        color: var(--ink);
    }

    .block-container {
        max-width: 1600px;
        padding: 1.5rem 2.5rem 3rem;
    }

    /* SIDEBAR */

    [data-testid="stSidebar"] {
        background: linear-gradient(160deg, #174EA6, #4285F4);
        min-width: 285px;
    }

    [data-testid="stSidebar"] * {
        color: white !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        font-size: 16px;
        line-height: 1.7;
    }

    .sidebar-brand {
        font-size: 29px;
        font-weight: 900;
        letter-spacing: -.8px;
        margin-top: 12px;
    }

    .sidebar-subtitle {
        font-size: 13px;
        letter-spacing: 1.4px;
        opacity: .85;
        font-weight: 700;
    }

    .sidebar-card {
        padding: 16px;
        border: 1px solid rgba(255,255,255,.3);
        background: rgba(255,255,255,.13);
        border-radius: 15px;
        margin: 18px 0;
        line-height: 1.7;
    }

    /* HERO */

    .hero {
        padding: 35px 38px;
        border-radius: 24px;
        color: white;
        background: linear-gradient(110deg, #174EA6, #4285F4);
        box-shadow: 0 12px 28px rgba(30,80,160,.2);
        margin-bottom: 24px;
        position: relative;
        overflow: hidden;
    }

    .hero::after {
        content: "⌂";
        position: absolute;
        right: 50px;
        top: -35px;
        font-size: 180px;
        font-weight: 900;
        opacity: .12;
    }

    .hero-tag {
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 2px;
        color: #EAF2FF;
        margin-bottom: 13px;
    }

    .hero-title {
        font-size: clamp(30px, 4vw, 46px);
        line-height: 1.15;
        font-weight: 900;
        letter-spacing: -1.5px;
        margin-bottom: 12px;
        color: white;
    }

    .hero-description {
        max-width: 720px;
        font-size: 16px;
        line-height: 1.7;
        color: #E8F1FF;
    }

    /* FOUR COLOR SECTION HEADERS */

    .section-band {
        padding: 17px 21px;
        border-radius: 14px;
        margin: 8px 0 15px;
        display: flex;
        align-items: center;
        gap: 14px;
    }

    .section-band.blue { background: #4285F4; color: white; }
    .section-band.red { background: #EA4335; color: white; }
    .section-band.yellow { background: #FBBC05; color: #26364F; }
    .section-band.green { background: #34A853; color: white; }

    .section-number {
        font-size: 27px;
        font-weight: 900;
        opacity: .9;
    }

    .section-name {
        font-size: 19px;
        font-weight: 900;
    }

    .section-help {
        font-size: 13px;
        opacity: .9;
        margin-top: 3px;
    }

    /* COLORFUL FORM BACKGROUND */

    [data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid rgba(255,255,255,.7);
        border-radius: 18px;
        background: rgba(255,255,255,.24);
        box-shadow: 0 7px 22px rgba(32,55,90,.06);
        padding: 8px;
    }

    /* INPUTS */

    label {
        font-size: 15px !important;
        font-weight: 750 !important;
        color: #172B4D !important;
    }

    [data-testid="stWidgetLabel"] p {
        font-size: 15px !important;
        font-weight: 750 !important;
    }

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {
        min-height: 51px;
        border-radius: 11px;
        background: #FFFFFF;
        border: 1px solid #D4DFF0;
    }

    div[data-baseweb="select"] span,
    div[data-baseweb="input"] input {
        font-size: 16px !important;
        color: #172B4D !important;
    }

    div[data-testid="stNumberInput"] button {
        background: #E8F0FE;
        color: #1967D2;
        border-color: #B9D0F6;
    }

    /* BUTTONS */

    .stFormSubmitButton > button {
        min-height: 57px;
        border: 0;
        border-radius: 14px;
        color: white;
        background: linear-gradient(100deg, #1967D2, #4285F4);
        font-size: 18px;
        font-weight: 900;
        box-shadow: 0 7px 18px rgba(66,133,244,.24);
    }

    .stFormSubmitButton > button:hover {
        color: white;
        background: #174EA6;
        transform: translateY(-2px);
    }

    .stButton > button {
        min-height: 48px;
        border-radius: 12px;
        border: 1px solid #4285F4;
        background: #E8F0FE;
        color: #174EA6;
        font-weight: 800;
    }

    /* RESULT */

    .result-card {
        padding: 30px;
        border-radius: 20px;
        background: linear-gradient(115deg, #137333, #34A853);
        color: white;
        box-shadow: 0 12px 27px rgba(52,168,83,.2);
        margin: 15px 0 22px;
    }

    .result-label {
        font-size: 14px;
        font-weight: 800;
        letter-spacing: 1.5px;
        color: #E4F5E8;
    }

    .result-price {
        font-size: clamp(32px, 5vw, 49px);
        font-weight: 900;
        letter-spacing: -1px;
        margin: 13px 0;
        overflow-wrap: anywhere;
        color: white;
    }

    .result-description {
        font-size: 14px;
        color: #E4F5E8;
        line-height: 1.6;
    }

    .summary-box {
        padding: 17px;
        border-radius: 14px;
        background: rgba(255,255,255,.75);
        border: 1px solid #D6E4F7;
        margin-bottom: 12px;
        min-height: 90px;
    }

    .summary-label {
        font-size: 12px;
        font-weight: 700;
        color: #65758E;
        margin-bottom: 7px;
    }

    .summary-value {
        font-size: 16px;
        font-weight: 850;
        color: #173B75;
        overflow-wrap: anywhere;
    }

    .footer {
        text-align: center;
        padding: 28px 10px;
        color: #51627C;
        font-size: 13px;
    }

    @media(max-width: 768px) {
        .block-container {
            padding: 1rem;
        }
        .hero {
            padding: 25px;
        }
        .hero-title {
            font-size: 31px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown(
        """
        <div style="padding:15px 5px 25px;">
            <div style="font-size:42px;">🏡</div>
            <div class="sidebar-brand">Property AI</div>
            <div class="sidebar-subtitle">SMART PRICE PREDICTOR</div>
        </div>
        <hr style="border-color:rgba(255,255,255,.3);">
        """,
        unsafe_allow_html=True,
    )

    st.markdown("## ✨ About")
    st.write(
        "A Machine Learning powered property price "
        "estimation application."
    )

    st.markdown(
        """
        <div class="sidebar-card">
            <b>🧠 MODEL DETAILS</b><br><br>
            Algorithm: Gradient Boosting<br>
            Features: 13<br>
            Dataset: 5,000 records
        </div>
        <div class="sidebar-card">
            <b>📊 HOW IT WORKS</b><br><br>
            1. Enter property details<br>
            2. Submit the form<br>
            3. View the estimated price
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption("Built with Python · Scikit-learn · Streamlit")


# --------------------------------------------------
# HERO
# --------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <div class="hero-tag">✦ INTELLIGENT PROPERTY ANALYSIS</div>
        <div class="hero-title">
            Discover your property's<br>estimated value.
        </div>
        <div class="hero-description">
            Enter your property information and get an estimated
            price powered by your trained Machine Learning model.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# FORM
# --------------------------------------------------

st.markdown("## 🏡 Property information")
st.caption("Complete all three sections to generate your prediction.")

with st.form("property_form"):

    # BLUE SECTION
    st.markdown(
        """
        <div class="section-band blue">
            <div class="section-number">01</div>
            <div>
                <div class="section-name">Location details</div>
                <div class="section-help">Choose the city and locality</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)

    with c1:
        city = st.selectbox(
            "City",
            ["Bengaluru", "Chandigarh", "Delhi",
             "Hyderabad", "Mumbai", "Pune"],
            key="city",
        )

    with c2:
        locality = st.text_input("Locality", key="locality")

    # RED SECTION
    st.markdown(
        """
        <div class="section-band red">
            <div class="section-number">02</div>
            <div>
                <div class="section-name">Property details</div>
                <div class="section-help">Enter size, configuration and furnishing</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)

    with c1:
        property_type = st.selectbox(
            "Property type",
            ["Apartment", "Independent House",
             "Builder Floor", "Villa", "Penthouse"],
            key="property_type",
        )

        bhk = st.number_input(
            "Bedrooms (BHK)", 1, 5, step=1, key="bhk"
        )

        size = st.number_input(
            "Property size (sq. ft.)",
            1, 50000, step=100, key="size",
        )

    with c2:
        year_built = st.number_input(
            "Year built", 1900, 2026, step=1, key="year_built"
        )

        furnishing = st.selectbox(
            "Furnishing status",
            ["Unfurnished", "Semi-Furnished", "Furnished"],
            key="furnishing",
        )

        parking = st.number_input(
            "Parking spaces", 0, 3, step=1, key="parking"
        )

    # YELLOW SECTION
    st.markdown(
        """
        <div class="section-band yellow">
            <div class="section-number">03</div>
            <div>
                <div class="section-name">Nearby facilities & ratings</div>
                <div class="section-help">Distances and location quality</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)

    with c1:
        metro = st.number_input(
            "Metro distance (km)", 0.0, 100.0,
            step=0.5, key="metro",
        )

        school = st.number_input(
            "School distance (km)", 0.0, 100.0,
            step=0.5, key="school",
        )

        hospital = st.number_input(
            "Hospital distance (km)", 0.0, 100.0,
            step=0.5, key="hospital",
        )

    with c2:
        location_rating = st.number_input(
            "Location rating (1–10)", 1, 10,
            step=1, key="location_rating",
        )

        amenities = st.number_input(
            "Amenities score (1–10)", 1, 10,
            step=1, key="amenities",
        )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    submitted = st.form_submit_button(
        "✨  Calculate Estimated Property Price",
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
        with st.spinner("Analyzing your property..."):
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

    st.markdown(
        """
        <div class="section-band green">
            <div class="section-number">04</div>
            <div>
                <div class="section-name">Your prediction</div>
                <div class="section-help">Your model-generated estimate is ready</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">ESTIMATED PROPERTY PRICE</div>
            <div class="result-price">₹{format_indian_number(result)}</div>
            <div class="result-description">
                Successfully generated using the trained Gradient Boosting model.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 📋 Property summary")

    summary = [
        ("Location", f"{details['Locality']}, {details['City']}"),
        ("Property type", details["Property_Type"]),
        ("Configuration", f"{details['BHK']} BHK"),
        ("Property size", f"{details['Size_sqft']:,.0f} sq. ft."),
        ("Year built", str(details["Year_Built"])),
        ("Furnishing", details["Furnishing_Status"]),
    ]

    cols = st.columns(3)

    for index, (label, value) in enumerate(summary):
        with cols[index % 3]:
            st.markdown(
                f"""
                <div class="summary-box">
                    <div class="summary-label">{label}</div>
                    <div class="summary-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.warning(
        "Currency and price unit in the original dataset are unverified. "
        "The ₹ symbol is an assumed display format only. "
        "This is an educational model estimate, not a verified market valuation."
    )

    st.button(
        "↻  Reset and predict another property",
        on_click=reset_form,
        use_container_width=True,
    )

else:
    st.markdown(
        """
        <div style="
            background:linear-gradient(100deg,#DCE8FC,#E0F1E4);
            border-radius:16px;
            padding:23px;
            text-align:center;
            color:#31517B;
            font-size:15px;
            font-weight:700;
            margin-top:20px;">
            ✨ Your prediction will appear here after you submit the form.
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown(
    """
    <div class="footer">
        <b>PROPERTY AI · SMART PRICE PREDICTOR</b><br>
        Powered by Machine Learning · Built with Streamlit
    </div>
    """,
    unsafe_allow_html=True,
)
