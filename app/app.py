
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from components import (
    render_header,
    render_section_header,
    render_stat_card,
    render_prediction_result,
    render_property_summary,
    render_footer,
)


# =========================================
# 1. APPLICATION CONFIGURATION
# =========================================

st.set_page_config(
    page_title="HomeValue | Property Estimator",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "AmesHousing.csv"
MODEL_PATH = BASE_DIR / "models" / "tuned_random_forest_pipeline.joblib"
CSS_PATH = Path(__file__).parent / "style.css"

FEATURE_GROUPS = {
    "Location & Land": [
        "MS SubClass", "MS Zoning", "Street", "Alley", "Lot Shape",
        "Land Contour", "Utilities", "Lot Config", "Land Slope",
        "Neighborhood", "Condition 1", "Condition 2",
        "Lot Frontage", "Lot Area",
    ],
    "Building & Exterior": [
        "Bldg Type", "House Style", "Overall Qual", "Overall Cond",
        "Year Built", "Year Remod/Add", "Roof Style", "Roof Matl",
        "Exterior 1st", "Exterior 2nd", "Mas Vnr Type",
        "Mas Vnr Area", "Exter Qual", "Exter Cond", "Foundation",
    ],
    "Basement & Utilities": [
        "Bsmt Qual", "Bsmt Cond", "Bsmt Exposure", "BsmtFin Type 1",
        "BsmtFin SF 1", "BsmtFin Type 2", "BsmtFin SF 2",
        "Bsmt Unf SF", "Total Bsmt SF", "Heating", "Heating QC",
        "Central Air", "Electrical",
    ],
    "Rooms & Interior": [
        "1st Flr SF", "2nd Flr SF", "Low Qual Fin SF", "Gr Liv Area",
        "Bsmt Full Bath", "Bsmt Half Bath", "Full Bath", "Half Bath",
        "Bedroom AbvGr", "Kitchen AbvGr", "Kitchen Qual",
        "TotRms AbvGrd", "Functional", "Fireplaces", "Fireplace Qu",
    ],
    "Garage & Outdoor": [
        "Garage Type", "Garage Yr Blt", "Garage Finish", "Garage Cars",
        "Garage Area", "Garage Qual", "Garage Cond", "Paved Drive",
        "Wood Deck SF", "Open Porch SF", "Enclosed Porch",
        "3Ssn Porch", "Screen Porch", "Pool Area", "Pool QC",
        "Fence", "Misc Feature", "Misc Val",
    ],
    "Sale Details": [
        "Mo Sold", "Yr Sold", "Sale Type", "Sale Condition",
    ],
}

ABSENCE_GROUPS = {
    "Garage": (
        ["Garage Type", "Garage Finish", "Garage Qual", "Garage Cond"],
        lambda data: data["Garage Cars"] == 0 and data["Garage Area"] == 0,
    ),
    "Basement": (
        ["Bsmt Qual", "Bsmt Cond", "Bsmt Exposure",
         "BsmtFin Type 1", "BsmtFin Type 2"],
        lambda data: data["Total Bsmt SF"] == 0,
    ),
    "Masonry": (
        ["Mas Vnr Type"],
        lambda data: data["Mas Vnr Area"] == 0,
    ),
    "Pool": (
        ["Pool QC"],
        lambda data: data["Pool Area"] == 0,
    ),
    "Fireplace": (
        ["Fireplace Qu"],
        lambda data: data["Fireplaces"] == 0,
    ),
}


# =========================================
# 2. LOAD DATA AND MODEL
# =========================================

@st.cache_data
def load_dataset():
    data = pd.read_csv(DATA_PATH)
    return data.drop(columns=["Order", "PID", "SalePrice"])


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    X_reference = load_dataset()
    model = load_model()
except FileNotFoundError as error:
    st.error(f"Required project file not found: {error}")
    st.stop()
except Exception as error:
    st.error(f"Could not load the application resources: {error}")
    st.stop()


# Confirm that the feature groups cover the expected columns.
grouped_features = [
    feature
    for features in FEATURE_GROUPS.values()
    for feature in features
]

if (
    len(grouped_features) != len(set(grouped_features))
    or set(grouped_features) != set(X_reference.columns)
):
    st.error("Feature configuration does not match the dataset's 79 input columns.")
    st.stop()


# =========================================
# 3. THEME
# =========================================

if "theme" not in st.session_state:
    st.session_state.theme = "light"

with st.sidebar:
    st.markdown("## 🏡 HomeValue")
    st.caption("Property Valuation Dashboard")
    st.divider()

    theme_choice = st.radio(
        "Appearance",
        ["Light", "Dark"],
        index=0 if st.session_state.theme == "light" else 1,
        horizontal=True,
    )

    st.session_state.theme = theme_choice.lower()

    st.divider()
    st.markdown("### About")
    st.caption(
        "Estimate residential property values using a "
        "trained Random Forest model and the Ames Housing dataset."
    )
    st.caption("Dataset location: Ames, Iowa, USA")


if st.session_state.theme == "dark":
    theme_css = """
    .stApp {
        --bg: #101820;
        --surface: #1a2632;
        --surface-alt: #243442;
        --text: #edf4f7;
        --muted: #a2b1bd;
        --border: #334553;
        --shadow: 0 8px 30px rgba(0,0,0,0.18);
    }
    """
else:
    theme_css = """
    .stApp {
        --bg: #f5f7fa;
        --surface: #ffffff;
        --surface-alt: #edf2f5;
        --text: #172b3a;
        --muted: #718096;
        --border: #e2e8f0;
        --shadow: 0 8px 30px rgba(15,35,50,0.06);
    }
    """

try:
    css = CSS_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}{theme_css}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    st.warning("style.css was not found. Default styling will be used.")


# =========================================
# 4. HEADER AND DASHBOARD
# =========================================

render_header()

st.markdown("### Your Property Valuation Workspace")
st.caption(
    "Enter the property's details below to receive an estimated "
    "market value from the trained machine learning pipeline."
)

col1, col2, col3 = st.columns(3)

with col1:
    render_stat_card("Dataset Records", "2,930", "Ames residential properties")

with col2:
    render_stat_card("Input Features", "79", "Property characteristics")

with col3:
    render_stat_card("Prediction Model", "Random Forest", "Tuned ML pipeline")

render_section_header(
    "Property Details",
    "Complete the sections below. Defaults are based on the dataset.",
)


# =========================================
# 5. PROPERTY INPUT FORM
# =========================================

input_values = {}

with st.form("property_prediction_form"):

    for section_index, (section, features) in enumerate(FEATURE_GROUPS.items()):

        with st.expander(
            f"{section_index + 1}. {section}",
            expanded=(section_index == 0),
        ):

            columns = st.columns(2)

            for index, feature in enumerate(features):
                column = columns[index % 2]
                series = X_reference[feature]

                with column:

                    if pd.api.types.is_numeric_dtype(series):
                        default = series.median()

                        if pd.isna(default):
                            default = 0

                        minimum = max(0, int(series.min())) if not series.isna().all() else 0
                        maximum = int(series.max()) if not series.isna().all() else 100

                        if pd.api.types.is_integer_dtype(series):
                            input_values[feature] = st.number_input(
                                feature,
                                min_value=minimum,
                                max_value=max(maximum, int(default)),
                                value=int(round(default)),
                                step=1,
                                key=f"input_{feature}",
                            )
                        else:
                            input_values[feature] = st.number_input(
                                feature,
                                min_value=float(minimum),
                                max_value=float(max(maximum, default)),
                                value=float(default),
                                step=1.0,
                                key=f"input_{feature}",
                            )

                    else:
                        options = sorted(
                            series.dropna().astype(str).unique().tolist()
                        )

                        if feature in ["Alley", "Fence", "Misc Feature"]:
                            options = ["Not present"] + options

                        if not options:
                            options = ["Unknown"]

                        mode = series.mode(dropna=True)
                        default = str(mode.iloc[0]) if not mode.empty else options[0]

                        selected_index = (
                            options.index(default)
                            if default in options
                            else 0
                        )

                        input_values[feature] = st.selectbox(
                            feature,
                            options,
                            index=selected_index,
                            key=f"input_{feature}",
                        )

    st.divider()

    submitted = st.form_submit_button(
        "🔍 Estimate Property Value",
        use_container_width=True,
    )


# =========================================
# 6. PREDICTION
# =========================================

if submitted:

    property_data = input_values.copy()

    # Convert optional / absent categories into missing values.
    # The saved preprocessing pipeline handles these values.
    for category, (columns, absence_check) in ABSENCE_GROUPS.items():
        if absence_check(property_data):
            for column in columns:
                property_data[column] = pd.NA

    for feature in ["Alley", "Fence", "Misc Feature"]:
        if property_data[feature] == "Not present":
            property_data[feature] = pd.NA

    input_df = pd.DataFrame(
        [property_data],
        columns=X_reference.columns,
    )

    try:
        prediction = float(model.predict(input_df)[0])

        if not pd.notna(prediction) or prediction < 0:
            raise ValueError("The model returned an invalid prediction.")

        st.session_state.last_prediction = prediction
        st.session_state.last_property = property_data

    except Exception as error:
        st.error(f"Prediction failed: {error}")


# =========================================
# 7. DISPLAY RESULTS
# =========================================

if "last_prediction" in st.session_state:

    st.divider()

    render_section_header(
        "Your Estimated Property Value",
        "The estimate is generated by the saved tuned Random Forest pipeline.",
    )

    prediction = st.session_state.last_prediction
    property_data = st.session_state.last_property

    render_prediction_result(prediction)

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        render_stat_card(
            "Estimated Price",
            f"${prediction:,.0f}",
            "Predicted property value in USD",
        )

    with result_col2:
        render_stat_card(
            "Living Area",
            f"{property_data['Gr Liv Area']:,} sq ft",
            "Above-ground living area",
        )

    summary = {
        "Neighborhood": property_data["Neighborhood"],
        "Overall Quality": property_data["Overall Qual"],
        "Bedrooms": property_data["Bedroom AbvGr"],
        "Bathrooms": (
            property_data["Full Bath"]
            + property_data["Half Bath"] * 0.5
        ),
        "Living Area": f"{property_data['Gr Liv Area']:,} sq ft",
        "Year Built": property_data["Year Built"],
    }

    render_property_summary(summary)

    st.info(
        "This is an educational model estimate based on historical "
        "Ames, Iowa housing data. It is not a professional appraisal "
        "or a guarantee of a property's current selling price."
    )


# =========================================
# 8. FOOTER
# =========================================

render_footer()
