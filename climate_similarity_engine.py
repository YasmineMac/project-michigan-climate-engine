import time

import numpy as np
import pandas as pd
import requests


# These are the climate measurements we compare between cities.
# Keeping this list in one place makes it easy to add/remove variables later.
CLIMATE_COLUMNS = [
    "temperature_range",
    "precipitation",
    "humidity",
    "solar_radiation",
    "heating_degree_days",
]

# These weights control how important each climate variable is.
# The weights should add up to 1.0, which means 100% of the score.
WEIGHTS = {
    "temperature_range": 0.30,
    "precipitation": 0.20,
    "humidity": 0.10,
    "solar_radiation": 0.10,
    "heating_degree_days": 0.30,
}

# Optional score boost when a candidate city has the same Koppen climate class
# as the target city. Set this to 0 if you want to turn the bonus off.
CLIMATE_ZONE_BONUS = 5

# Optional score boost when a candidate city has the same broad biome as the
# target city. Set this to 0 if you want to turn the bonus off.
BIOME_BONUS = 3

# Main input and output files.
CITY_DATA_FILE = "cities_master.csv.xlsx"
FILTERED_CITIES_FILE = "filtered_diverse_cities.csv"
CANDIDATE_PROFILES_FILE = "candidate_climate_profiles.csv"
RANKED_ANALOGUES_FILE = "ranked_analogue_cities.csv"

# The target city is the place we want analogues for.
TARGET_CITY_NAME = "Detroit"
TARGET_COUNTRY_NAME = "United States"

# Number of sampled candidate cities to enrich and score.
# The current sampled dataset has 166 rows, so this processes the full sample.
MAX_CITIES_TO_PROCESS = 166

# Use one full year of weather data for every city.
CLIMATE_YEAR = 2023


def get_summer_winter_months(lat):
    """
    Return the warm-season and cool-season months for a city.

    Koppen rules compare summer rain with winter rain. The warm half of the
    year is April-September in the Northern Hemisphere and October-March in the
    Southern Hemisphere.
    """
    if lat >= 0:
        return [4, 5, 6, 7, 8, 9], [1, 2, 3, 10, 11, 12]

    return [1, 2, 3, 10, 11, 12], [4, 5, 6, 7, 8, 9]


def calculate_dry_climate_threshold(annual_temp, monthly_precip, summer_months):
    """
    Calculate the precipitation threshold used for dry B climates.

    This is a simplified Koppen-Geiger rule. Hotter places need more rainfall
    to avoid being classified as dry. Places with summer-heavy rainfall also
    need more annual rain because evaporation is higher in the warm season.
    """
    annual_precip = monthly_precip.sum()
    summer_precip = monthly_precip.loc[summer_months].sum()
    summer_precip_share = summer_precip / annual_precip if annual_precip > 0 else 0

    if summer_precip_share >= 0.70:
        seasonal_adjustment = 280
    elif summer_precip_share >= 0.30:
        seasonal_adjustment = 140
    else:
        seasonal_adjustment = 0

    return 20 * annual_temp + seasonal_adjustment


def classify_tropical_climate(monthly_precip):
    """
    Classify tropical A climates.

    Tropical climates have every month at or above 18C. Their subtypes depend
    on how dry the driest month is.
    """
    annual_precip = monthly_precip.sum()
    driest_month_precip = monthly_precip.min()

    if driest_month_precip >= 60:
        return "Af"
    if driest_month_precip >= 100 - (annual_precip / 25):
        return "Am"
    return "Aw"


def classify_dry_climate(annual_temp, annual_precip, dry_threshold):
    """
    Classify dry B climates.

    BW means desert and BS means steppe. The final h/k letter separates hot
    dry climates from cold dry climates.
    """
    dryness_type = "BW" if annual_precip < dry_threshold * 0.50 else "BS"
    temperature_type = "h" if annual_temp >= 18 else "k"

    return f"{dryness_type}{temperature_type}"


def classify_temperature_subtype(monthly_temp, main_group):
    """
    Choose the final temperature letter for C and D climates.

    a = hot summer, b = warm summer, c = short/cool summer, d = very cold
    winter. The d subtype is only used for continental D climates.
    """
    warmest_month_temp = monthly_temp.max()
    coldest_month_temp = monthly_temp.min()
    months_above_10 = (monthly_temp > 10).sum()

    if warmest_month_temp >= 22:
        return "a"
    if months_above_10 >= 4:
        return "b"
    if main_group == "D" and coldest_month_temp <= -38:
        return "d"
    return "c"


def classify_precipitation_subtype(monthly_precip, summer_months, winter_months):
    """
    Choose the middle precipitation letter for C and D climates.

    s = dry summer, w = dry winter, f = wet all year.
    """
    summer_precip = monthly_precip.loc[summer_months]
    winter_precip = monthly_precip.loc[winter_months]

    driest_summer = summer_precip.min()
    wettest_summer = summer_precip.max()
    driest_winter = winter_precip.min()
    wettest_winter = winter_precip.max()

    if driest_summer < 40 and driest_summer < wettest_winter / 3:
        return "s"
    if driest_winter < wettest_summer / 10:
        return "w"
    return "f"


def determine_koppen_class(monthly_temp, monthly_precip, lat):
    """
    Determine a simplified Koppen climate class from monthly climate data.

    This classifier returns familiar classes such as Dfa, Cfb, BSk, Aw, or ET.
    It is good for broad analogue scoring, but it is still an approximation
    because full Koppen maps often use longer 30-year climate normals.
    """
    summer_months, winter_months = get_summer_winter_months(lat)

    annual_temp = monthly_temp.mean()
    annual_precip = monthly_precip.sum()
    warmest_month_temp = monthly_temp.max()
    coldest_month_temp = monthly_temp.min()
    dry_threshold = calculate_dry_climate_threshold(
        annual_temp,
        monthly_precip,
        summer_months,
    )

    # A: tropical climates are warm all year.
    if coldest_month_temp >= 18:
        return classify_tropical_climate(monthly_precip)

    # B: dry climates are identified before temperate/continental groups.
    if annual_precip < dry_threshold:
        return classify_dry_climate(annual_temp, annual_precip, dry_threshold)

    # E: polar climates never have a month above 10C.
    if warmest_month_temp <= 10:
        return "ET" if warmest_month_temp > 0 else "EF"

    # C and D climates both have at least one month above 10C.
    # This script uses 0C as the C/D winter boundary.
    main_group = "C" if coldest_month_temp > 0 else "D"
    precipitation_subtype = classify_precipitation_subtype(
        monthly_precip,
        summer_months,
        winter_months,
    )
    temperature_subtype = classify_temperature_subtype(monthly_temp, main_group)

    return f"{main_group}{precipitation_subtype}{temperature_subtype}"


def determine_biome(
    lat,
    annual_temp,
    precipitation,
    humidity,
    solar_radiation,
    heating_degree_days,
    climate_zone,
):
    """
    Classify a city into a broad biome using climate variables and latitude.

    This is a simple rule-based model, not a detailed ecological survey. It is
    useful for comparing cities at a high level: forest, grassland, desert,
    tropical, boreal, tundra, and similar broad categories.
    """
    absolute_lat = abs(lat)

    # Very cold, high-latitude places are tundra-like even if precipitation is
    # not extremely low, because short cool summers limit plant growth.
    if absolute_lat >= 60 and annual_temp < 2:
        return "tundra"

    # Long cold seasons and cool annual temperatures point toward boreal forest
    # or taiga conditions.
    if annual_temp < 5 and heating_degree_days > 3500:
        return "boreal_forest"

    # Low rainfall and low humidity indicate dryland biomes.
    if precipitation < 250 and humidity < 55:
        return "desert"
    if precipitation < 500 and humidity < 65:
        return "semi_arid_steppe"

    # Warm, wet, low-latitude climates are tropical.
    if absolute_lat < 25 and annual_temp >= 18 and precipitation >= 1200:
        if precipitation >= 2000 and humidity >= 75:
            return "tropical_rainforest"
        return "tropical_seasonal_forest"

    # Warm dry summers, high sun, and moderate rain fit Mediterranean-style
    # shrubland/woodland.
    if climate_zone.startswith("Cs") or (
        30 <= absolute_lat <= 45
        and 400 <= precipitation <= 900
        and solar_radiation >= 15
    ):
        return "mediterranean_shrubland"

    # Moderate rainfall often supports grasslands, especially when humidity is
    # not high enough for closed-canopy forest.
    if 500 <= precipitation < 900 and humidity < 70:
        return "temperate_grassland"

    # Moist mid-latitude climates usually support broadleaf or mixed forest.
    if 5 <= annual_temp < 18 and precipitation >= 700:
        return "temperate_forest"

    # Hot, humid climates that are not wet enough for rainforest are grouped as
    # subtropical forest.
    if annual_temp >= 18 and precipitation >= 900:
        return "subtropical_forest"

    # A final fallback for places that are moderately wet but do not meet the
    # more specific rules above.
    return "mixed_grassland_woodland"


def get_climate_summary(lat, lng, year=CLIMATE_YEAR):
    """
    Download one year of weather data and summarize it into climate variables.

    The Open-Meteo archive API gives daily and hourly weather records. This
    function turns those detailed records into one simple climate profile.
    """
    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": lat,
        "longitude": lng,
        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "shortwave_radiation_sum",
        ],
        "hourly": ["relative_humidity_2m"],
        "timezone": "auto",
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()

    daily = pd.DataFrame(data["daily"])
    hourly = pd.DataFrame(data["hourly"])

    daily["time"] = pd.to_datetime(daily["time"])
    daily["month"] = daily["time"].dt.month

    temp_max = daily["temperature_2m_max"].astype(float)
    temp_min = daily["temperature_2m_min"].astype(float)
    temp_mean = (temp_max + temp_min) / 2
    daily["temperature_mean"] = temp_mean
    daily["precipitation_sum"] = daily["precipitation_sum"].astype(float)

    # Temperature range: difference between the hottest high and coldest low.
    temperature_range = temp_max.max() - temp_min.min()

    # Precipitation: total rain/snow over the year.
    precipitation = daily["precipitation_sum"].sum()

    # Annual mean temperature is used for broad biome classification.
    annual_temp = temp_mean.mean()

    # Solar radiation and humidity are averaged over the year.
    solar_radiation = daily["shortwave_radiation_sum"].astype(float).mean()
    humidity = hourly["relative_humidity_2m"].astype(float).mean()

    # Heating degree days estimate how much heating a place needs.
    # 18C is a common baseline indoor comfort temperature.
    heating_degree_days = np.maximum(18 - temp_mean, 0).sum()

    # Koppen classes use monthly temperature and precipitation patterns.
    monthly_temp = daily.groupby("month")["temperature_mean"].mean()
    monthly_precip = daily.groupby("month")["precipitation_sum"].sum()
    climate_zone = determine_koppen_class(monthly_temp, monthly_precip, lat)
    biome = determine_biome(
        lat=lat,
        annual_temp=annual_temp,
        precipitation=precipitation,
        humidity=humidity,
        solar_radiation=solar_radiation,
        heating_degree_days=heating_degree_days,
        climate_zone=climate_zone,
    )

    return {
        "temperature_range": temperature_range,
        "precipitation": precipitation,
        "humidity": humidity,
        "solar_radiation": solar_radiation,
        "heating_degree_days": heating_degree_days,
        "climate_zone": climate_zone,
        "biome": biome,
    }


def load_city_dataset(file_path):
    """Load the city dataset from Excel."""
    return pd.read_excel(file_path)


def assign_region(row):
    """
    Add a rough world region based on longitude.

    This is intentionally simple. It is used only to make the sample more
    geographically diverse, not for final scoring.
    """
    lng = row["lng"]

    if -170 <= lng <= -30:
        return "Americas"
    if -30 < lng <= 60:
        return "Europe_Africa_MiddleEast"
    if 60 < lng <= 180:
        return "Asia_Oceania"
    return "Other"


def filter_candidate_cities(cities):
    """
    Keep cities that are large enough and in a broad temperate latitude band.

    This avoids tiny settlements and extreme polar/tropical outliers while
    still leaving a broad global set of possible analogues.
    """
    filtered = cities[
        (cities["population"] >= 20000)
        & (cities["lat"] >= 20)
        & (cities["lat"] <= 70)
    ].copy()

    filtered["region"] = filtered.apply(assign_region, axis=1)
    return filtered


def create_diverse_city_sample(filtered_cities):
    """
    Build a smaller candidate list with broad geographic coverage.

    Steps:
    1. Sample up to 150 cities from each rough region.
    2. Keep at most 5 cities per country so one country does not dominate.
    3. Shuffle the final rows so they are not simply population-ranked.
    """
    regional_samples = []

    for _, region_rows in filtered_cities.groupby("region"):
        sample_size = min(len(region_rows), 150)
        regional_samples.append(region_rows.sample(sample_size, random_state=42))

    sampled = pd.concat(regional_samples, ignore_index=True)

    sampled = (
        sampled.sort_values("population", ascending=False)
        .groupby("country", group_keys=False)
        .head(5)
        .reset_index(drop=True)
    )

    return sampled.sample(frac=1, random_state=42).reset_index(drop=True)


def find_target_city(cities, city_name, country_name):
    """Find the row for the target city in the dataset."""
    matching_rows = cities[
        (cities["city"].str.lower() == city_name.lower())
        & (cities["country"].str.lower() == country_name.lower())
    ]

    if matching_rows.empty:
        raise ValueError(f"Could not find {city_name}, {country_name}.")

    # If there are multiple matches, use the most populated one.
    return matching_rows.sort_values("population", ascending=False).iloc[0]


def create_climate_profile(city_row, year=CLIMATE_YEAR):
    """
    Create one city profile by combining location data with climate data.

    The returned dictionary contains regular city columns plus the climate
    columns listed in CLIMATE_COLUMNS.
    """
    climate = get_climate_summary(city_row["lat"], city_row["lng"], year=year)

    return {
        **city_row.to_dict(),
        **climate,
    }


def create_candidate_climate_profiles(
    candidate_cities,
    max_cities_to_process,
    year=CLIMATE_YEAR,
):
    """
    Create climate profiles for candidate cities.

    A tiny pause is included between requests to be polite to the API.
    """
    profiles = []

    # Use the sampled dataframe as the source of candidates. The setting at
    # the top of the file is still useful if you later want to test fewer rows.
    cities_to_score = candidate_cities.iloc[:max_cities_to_process]

    for _, city_row in cities_to_score.iterrows():
        print(f"Getting climate for {city_row['city']}, {city_row['country']}...")
        profiles.append(create_climate_profile(city_row, year=year))
        time.sleep(0.2)

    return pd.DataFrame(profiles)


def validate_weights():
    """
    Check that the WEIGHTS dictionary is ready for scoring.

    This catches common mistakes, such as forgetting a climate variable or
    using weights that do not add up to 1.0.
    """
    missing_columns = [column for column in CLIMATE_COLUMNS if column not in WEIGHTS]

    if missing_columns:
        raise ValueError(f"Missing weights for: {missing_columns}")

    total_weight = sum(WEIGHTS[column] for column in CLIMATE_COLUMNS)

    if not np.isclose(total_weight, 1.0):
        raise ValueError(f"WEIGHTS must add up to 1.0. Current total: {total_weight}")


def calculate_similarity_scores(target_profile, candidate_profiles):
    """
    Compare every candidate city with the target city.

    Method:
    1. For each climate variable, calculate the absolute difference from the
       target city.
    2. Normalize each difference by that variable's overall range so variables
       with large numbers, like precipitation, do not overpower everything.
    3. Multiply each normalized difference by that variable's weight.
    4. Add the weighted differences together.
    5. Convert the result to a 0-100 base similarity score.
    6. Add the optional climate zone bonus when the Koppen class matches.
    7. Add the optional biome bonus when the broad biome matches.

    A higher score means the candidate city is more similar to the target.
    """
    validate_weights()

    scored_profiles = candidate_profiles.copy()

    for column in CLIMATE_COLUMNS:
        target_value = target_profile[column]
        all_values = pd.concat(
            [pd.Series([target_value]), scored_profiles[column]],
            ignore_index=True,
        )

        value_range = all_values.max() - all_values.min()

        # If every city has the same value, this variable adds no difference.
        if value_range == 0:
            scored_profiles[f"{column}_difference"] = 0
        else:
            scored_profiles[f"{column}_difference"] = (
                (scored_profiles[column] - target_value).abs() / value_range
            )

        # This shows how much this variable contributes to the final score.
        scored_profiles[f"{column}_weighted_difference"] = (
            scored_profiles[f"{column}_difference"] * WEIGHTS[column]
        )

    weighted_difference_columns = [
        f"{column}_weighted_difference" for column in CLIMATE_COLUMNS
    ]
    scored_profiles["weighted_climate_difference"] = scored_profiles[
        weighted_difference_columns
    ].sum(axis=1)

    scored_profiles["base_similarity_score"] = (
        (1 - scored_profiles["weighted_climate_difference"]) * 100
    ).clip(lower=0, upper=100)

    # climate_zone_bonus is optional because CLIMATE_ZONE_BONUS can be set to 0.
    scored_profiles["target_climate_zone"] = target_profile["climate_zone"]
    scored_profiles["climate_zone_match"] = (
        scored_profiles["climate_zone"] == target_profile["climate_zone"]
    )
    scored_profiles["climate_zone_bonus"] = np.where(
        scored_profiles["climate_zone_match"],
        CLIMATE_ZONE_BONUS,
        0,
    )

    # biome_bonus is optional because BIOME_BONUS can be set to 0.
    scored_profiles["target_biome"] = target_profile["biome"]
    scored_profiles["biome_match"] = scored_profiles["biome"] == target_profile["biome"]
    scored_profiles["biome_bonus"] = np.where(
        scored_profiles["biome_match"],
        BIOME_BONUS,
        0,
    )

    scored_profiles["similarity_score"] = (
        scored_profiles["base_similarity_score"]
        + scored_profiles["climate_zone_bonus"]
        + scored_profiles["biome_bonus"]
    ).clip(lower=0, upper=100)

    return scored_profiles.sort_values("similarity_score", ascending=False)


def save_ranked_analogues(ranked_profiles, output_file):
    """Save the ranked analogue cities to a tidy CSV file."""
    difference_columns = [f"{column}_difference" for column in CLIMATE_COLUMNS]
    weighted_difference_columns = [
        f"{column}_weighted_difference" for column in CLIMATE_COLUMNS
    ]

    output_columns = [
        "city",
        "country",
        "region",
        "lat",
        "lng",
        "population",
        "climate_zone",
        "target_climate_zone",
        "biome",
        "target_biome",
        *CLIMATE_COLUMNS,
        *difference_columns,
        *weighted_difference_columns,
        "weighted_climate_difference",
        "base_similarity_score",
        "climate_zone_match",
        "climate_zone_bonus",
        "biome_match",
        "biome_bonus",
        "similarity_score",
    ]

    ranked_profiles[output_columns].to_csv(output_file, index=False)


def main():
    """Run the full climate analogue workflow."""
    print("Loading city dataset...")
    cities = load_city_dataset(CITY_DATA_FILE)

    print("Filtering candidate cities...")
    filtered_cities = filter_candidate_cities(cities)
    diverse_cities = create_diverse_city_sample(filtered_cities)
    diverse_cities.to_csv(FILTERED_CITIES_FILE, index=False)

    # Do not compare Detroit with itself if it appears in the candidate sample.
    candidate_cities = diverse_cities[
        ~(
            (diverse_cities["city"].str.lower() == TARGET_CITY_NAME.lower())
            & (diverse_cities["country"].str.lower() == TARGET_COUNTRY_NAME.lower())
        )
    ].copy()

    print(f"Creating target climate profile for {TARGET_CITY_NAME}...")
    target_city = find_target_city(cities, TARGET_CITY_NAME, TARGET_COUNTRY_NAME)
    target_profile = create_climate_profile(target_city)

    cities_to_process = min(len(candidate_cities), MAX_CITIES_TO_PROCESS)
    print(f"Creating climate profiles for {cities_to_process} candidate cities...")
    candidate_profiles = create_candidate_climate_profiles(
        candidate_cities,
        max_cities_to_process=MAX_CITIES_TO_PROCESS,
    )
    candidate_profiles.to_csv(CANDIDATE_PROFILES_FILE, index=False)

    print("Calculating similarity scores...")
    ranked_profiles = calculate_similarity_scores(target_profile, candidate_profiles)
    save_ranked_analogues(ranked_profiles, RANKED_ANALOGUES_FILE)

    print(f"Saved filtered cities: {FILTERED_CITIES_FILE}")
    print(f"Saved candidate profiles: {CANDIDATE_PROFILES_FILE}")
    print(f"Saved ranked analogues: {RANKED_ANALOGUES_FILE}")
    print("\nTop climate analogues:")
    print(
        ranked_profiles[
            [
                "city",
                "country",
                "climate_zone",
                "biome",
                "climate_zone_bonus",
                "biome_bonus",
                "similarity_score",
            ]
        ].head(10)
    )


if __name__ == "__main__":
    main()
