import pandas as pd
import streamlit as st

from climate_similarity_engine import (
    CITY_DATA_FILE,
    CLIMATE_COLUMNS,
    CANDIDATE_PROFILES_FILE,
    TARGET_CITY_NAME,
    TARGET_COUNTRY_NAME,
    create_climate_profile,
    find_target_city,
    load_city_dataset,
)


# Streamlit page setup.
st.set_page_config(
    page_title="Vernacular Climate Engine",
    layout="wide",
)


# Friendly labels for the climate variables shown in the sidebar.
WEIGHT_LABELS = {
    "temperature_range": "Temperature range",
    "precipitation": "Precipitation",
    "humidity": "Humidity",
    "solar_radiation": "Solar radiation",
    "heating_degree_days": "Heating degree days",
}


@st.cache_data
def load_cities():
    """Load the full city lookup table once and reuse it."""
    return load_city_dataset(CITY_DATA_FILE)


@st.cache_data
def load_candidate_profiles():
    """Load the already-enriched candidate climate profiles."""
    return pd.read_csv(CANDIDATE_PROFILES_FILE)


def get_country_options(cities):
    """Return a sorted list of country names for the country dropdown."""
    return sorted(cities["country"].dropna().unique())


def get_city_options(cities, country_name):
    """Return searchable city names for the selected country."""
    country_cities = cities[cities["country"] == country_name].copy()
    country_cities = country_cities.sort_values(["city", "population"])
    return country_cities["city"].dropna().unique().tolist()


@st.cache_data(show_spinner=False)
def get_target_profile(city_name, country_name):
    """
    Find the target city and download its climate profile.

    Streamlit caches the result, so changing sliders does not repeatedly call
    the weather API for the same target city.
    """
    cities = load_cities()
    target_city = find_target_city(cities, city_name, country_name)
    return create_climate_profile(target_city)


def normalize_weights(raw_weights):
    """
    Convert user slider values into weights that add up to 1.0.

    This lets users move sliders freely without needing to do mental math.
    """
    total_weight = sum(raw_weights.values())

    if total_weight == 0:
        equal_weight = 1 / len(raw_weights)
        return {column: equal_weight for column in raw_weights}

    return {
        column: weight / total_weight
        for column, weight in raw_weights.items()
    }


def calculate_ranked_cities(target_profile, candidate_profiles, weights):
    """
    Score candidate cities against the target city.

    Each climate variable is normalized before scoring. That prevents large
    variables, such as annual precipitation, from overpowering smaller ones,
    such as humidity.
    """
    ranked = candidate_profiles.copy()

    for column in CLIMATE_COLUMNS:
        target_value = target_profile[column]
        all_values = pd.concat(
            [pd.Series([target_value]), ranked[column]],
            ignore_index=True,
        )
        value_range = all_values.max() - all_values.min()

        if value_range == 0:
            ranked[f"{column}_difference"] = 0
        else:
            ranked[f"{column}_difference"] = (
                (ranked[column] - target_value).abs() / value_range
            )

        ranked[f"{column}_weighted_difference"] = (
            ranked[f"{column}_difference"] * weights[column]
        )

    weighted_difference_columns = [
        f"{column}_weighted_difference" for column in CLIMATE_COLUMNS
    ]
    ranked["weighted_climate_difference"] = ranked[
        weighted_difference_columns
    ].sum(axis=1)

    ranked["similarity_score"] = (
        (1 - ranked["weighted_climate_difference"]) * 100
    ).clip(lower=0, upper=100)

    ranked["target_city"] = target_profile["city"]
    ranked["target_country"] = target_profile["country"]

    if "climate_zone" in ranked.columns and "climate_zone" in target_profile:
        ranked["target_climate_zone"] = target_profile["climate_zone"]

    if "biome" in ranked.columns and "biome" in target_profile:
        ranked["target_biome"] = target_profile["biome"]

    ranked = ranked.sort_values("similarity_score", ascending=False).reset_index(drop=True)
    ranked["rank"] = ranked.index + 1

    return ranked


def remove_target_from_candidates(candidate_profiles, city_name, country_name):
    """Do not compare the target city with itself if it is in the candidate CSV."""
    same_city = candidate_profiles["city"].str.lower() == city_name.lower()
    same_country = candidate_profiles["country"].str.lower() == country_name.lower()
    return candidate_profiles[~(same_city & same_country)].copy()


def create_target_export_row(target_profile):
    """
    Create the first CSV row for the selected target city.

    The target is a perfect match with itself, so its rank is 0, similarity is
    100, and all climate difference values are 0.
    """
    target_row = {
        "rank": 0,
        "target_city": target_profile["city"],
        "target_country": target_profile["country"],
        "city": target_profile["city"],
        "country": target_profile["country"],
        "region": "Target",
        "lat": target_profile.get("lat"),
        "lng": target_profile.get("lng"),
        "population": target_profile.get("population"),
        "similarity_score": 100,
        "weighted_climate_difference": 0,
        "climate_zone": target_profile.get("climate_zone"),
        "target_climate_zone": target_profile.get("climate_zone"),
        "biome": target_profile.get("biome"),
        "target_biome": target_profile.get("biome"),
    }

    for column in CLIMATE_COLUMNS:
        target_row[column] = target_profile[column]
        target_row[f"{column}_difference"] = 0
        target_row[f"{column}_weighted_difference"] = 0

    return pd.DataFrame([target_row])


def create_orange_csv(ranked_results, target_profile):
    """
    Prepare a simple, flat CSV for Orange with the target city first.

    Orange works best with plain column names, no index column, and regular
    numeric/text values.
    """
    target_row = create_target_export_row(target_profile)
    export_rows = pd.concat([target_row, ranked_results], ignore_index=True)

    preferred_columns = [
        "rank",
        "target_city",
        "target_country",
        "city",
        "country",
        "region",
        "lat",
        "lng",
        "population",
        "similarity_score",
        "weighted_climate_difference",
        "climate_zone",
        "target_climate_zone",
        "biome",
        "target_biome",
        *CLIMATE_COLUMNS,
        *[f"{column}_difference" for column in CLIMATE_COLUMNS],
        *[f"{column}_weighted_difference" for column in CLIMATE_COLUMNS],
    ]
    available_columns = [
        column for column in preferred_columns
        if column in export_rows.columns
    ]

    orange_ready = export_rows[available_columns].copy()

    # Round numeric values to keep the downloaded file readable.
    numeric_columns = orange_ready.select_dtypes(include="number").columns
    orange_ready[numeric_columns] = orange_ready[numeric_columns].round(4)

    return orange_ready.to_csv(index=False).encode("utf-8")


def show_weight_controls():
    """Create sidebar sliders and return normalized weights."""
    st.sidebar.header("Weights")
    st.sidebar.caption("Higher weight means that climate variable matters more.")

    raw_weights = {}
    default_weights = {
        "temperature_range": 0.30,
        "precipitation": 0.20,
        "humidity": 0.10,
        "solar_radiation": 0.10,
        "heating_degree_days": 0.30,
    }

    for column in CLIMATE_COLUMNS:
        raw_weights[column] = st.sidebar.slider(
            WEIGHT_LABELS[column],
            min_value=0.0,
            max_value=1.0,
            value=default_weights[column],
            step=0.05,
        )

    weights = normalize_weights(raw_weights)

    st.sidebar.caption("Weights are normalized automatically so they add up to 1.")

    return weights


def main():
    """Run the Streamlit app."""
    st.title("Vernacular Climate Engine")
    st.caption(
        "Find climate analogue cities, compare them by adjustable climate weights, "
        "and export a CSV that can be opened in Orange."
    )

    cities = load_cities()
    st.sidebar.header("Target City")
    st.sidebar.caption("Select the reference city used for climate comparison.")

    country_options = get_country_options(cities)
    default_country_index = country_options.index(TARGET_COUNTRY_NAME)
    country_name = st.sidebar.selectbox(
        "Country",
        country_options,
        index=default_country_index,
    )

    city_options = get_city_options(cities, country_name)
    default_city_index = 0
    if country_name == TARGET_COUNTRY_NAME and TARGET_CITY_NAME in city_options:
        default_city_index = city_options.index(TARGET_CITY_NAME)
    city_name = st.sidebar.selectbox(
        "City",
        city_options,
        index=default_city_index,
    )

    number_of_results = st.sidebar.number_input(
        "Number of results",
        min_value=1,
        max_value=200,
        value=25,
        step=1,
    )
    st.sidebar.caption("This controls how many analogues are shown and exported.")
    weights = show_weight_controls()

    candidate_profiles = load_candidate_profiles()
    candidate_profiles = remove_target_from_candidates(
        candidate_profiles,
        city_name,
        country_name,
    )

    try:
        with st.spinner("Creating target city climate profile..."):
            target_profile = get_target_profile(city_name, country_name)
    except Exception as error:
        st.error(f"Could not create target profile: {error}")
        st.stop()

    ranked_results = calculate_ranked_cities(
        target_profile,
        candidate_profiles,
        weights,
    )
    top_results = ranked_results.head(number_of_results)

    st.subheader(f"Most Similar Cities to {city_name}, {country_name}")

    table_columns = [
        "rank",
        "city",
        "country",
        "similarity_score",
        "climate_zone",
        "biome",
        "temperature_range",
        "precipitation",
        "humidity",
        "solar_radiation",
        "heating_degree_days",
    ]
    visible_columns = [
        column for column in table_columns
        if column in top_results.columns
    ]

    st.dataframe(
        top_results[visible_columns],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Map")
    st.caption("Result cities are shown as dots using their latitude and longitude.")
    st.map(
        top_results[["lat", "lng"]].dropna(),
        latitude="lat",
        longitude="lng",
        size=30,
    )

    csv_data = create_orange_csv(top_results, target_profile)

    st.download_button(
        label="Download CSV for Orange",
        data=csv_data,
        file_name="ranked_analogue_cities_orange.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
