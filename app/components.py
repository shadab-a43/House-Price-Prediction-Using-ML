
import streamlit as st


def render_header():
    """Display the application header."""

    st.markdown(
        """
        <div class="app-header">
            <div class="header-tag">REAL ESTATE INTELLIGENCE</div>
            <h1>HomeValue<span>.</span></h1>
            <p>Smart property valuation powered by Machine Learning</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_section_header(title, description=None):
    """Display a consistent section heading."""

    st.markdown(
        f"""
        <div class="section-heading">
            <h3>{title}</h3>
            {f'<p>{description}</p>' if description else ''}
        </div>
        """,
        unsafe_allow_html=True
    )


def render_stat_card(label, value, caption=""):
    """Display a dashboard metric card."""

    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_prediction_result(price):
    """Display the predicted property price."""

    formatted_price = f"${price:,.0f}"

    st.markdown(
        f"""
        <div class="prediction-card">
            <div class="prediction-label">ESTIMATED PROPERTY VALUE</div>
            <div class="prediction-price">{formatted_price}</div>
            <div class="prediction-note">
                Machine Learning model estimate · USD
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_property_summary(summary):
    """Display a compact property summary."""

    items = "".join(
        f"""
        <div class="summary-item">
            <span>{label}</span>
            <strong>{value}</strong>
        </div>
        """
        for label, value in summary.items()
    )

    st.markdown(
        f"""
        <div class="summary-card">
            <h4>Property Overview</h4>
            {items}
        </div>
        """,
        unsafe_allow_html=True
    )


def render_footer():
    """Display application footer."""

    st.markdown(
        """
        <div class="app-footer">
            <p>HomeValue · Built with Python, Streamlit & Scikit-learn</p>
            <span>Educational Machine Learning Project · Ames Housing Dataset</span>
        </div>
        """,
        unsafe_allow_html=True
    )
