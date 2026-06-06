import pandas as pd


# Input and output files for this ecology layer.
INPUT_FILE = "candidate_climate_profiles.csv"
OUTPUT_FILE = "ecological_profiles.csv"


def calculate_latitude_band(lat):
    """
    Convert latitude into a broad ecological latitude band.

    Latitude strongly affects day length, seasonality, temperature, and the
    kinds of ecosystems that can thrive in a place.
    """
    absolute_lat = abs(lat)

    if absolute_lat < 23.5:
        return "tropical"
    if absolute_lat < 35:
        return "subtropical"
    if absolute_lat < 55:
        return "temperate"
    if absolute_lat < 66.5:
        return "subpolar"
    return "polar"


def estimate_annual_temperature(heating_degree_days):
    """
    Estimate broad annual warmth from heating degree days.

    The main climate engine does not export annual mean temperature directly.
    Heating degree days tell us how cold the year is overall, so this gives us
    a simple warmth proxy for biome and agriculture rules.
    """
    if heating_degree_days < 500:
        return "hot"
    if heating_degree_days < 2000:
        return "warm"
    if heating_degree_days < 4000:
        return "cool"
    return "cold"


def calculate_biome(row):
    """
    Infer a broad biome from climate variables and latitude.

    If the climate engine already created a biome column, use it. Otherwise,
    fall back to these simple rules.
    """
    if "biome" in row and pd.notna(row["biome"]):
        return row["biome"]

    lat = row["lat"]
    precipitation = row["precipitation"]
    humidity = row["humidity"]
    solar_radiation = row["solar_radiation"]
    heating_degree_days = row["heating_degree_days"]
    latitude_band = calculate_latitude_band(lat)
    warmth = estimate_annual_temperature(heating_degree_days)

    if latitude_band in ["polar", "subpolar"] and warmth == "cold":
        return "tundra"
    if warmth == "cold":
        return "boreal_forest"
    if precipitation < 250 and humidity < 55:
        return "desert"
    if precipitation < 500 and humidity < 65:
        return "semi_arid_steppe"
    if latitude_band == "tropical" and precipitation >= 1800 and humidity >= 75:
        return "tropical_rainforest"
    if latitude_band == "tropical" and precipitation >= 900:
        return "tropical_seasonal_forest"
    if 30 <= abs(lat) <= 45 and 400 <= precipitation <= 900 and solar_radiation >= 15:
        return "mediterranean_shrubland"
    if precipitation >= 700 and humidity >= 65:
        return "temperate_forest"
    if 500 <= precipitation < 900:
        return "temperate_grassland"
    return "mixed_grassland_woodland"


def calculate_coastal(row):
    """
    Estimate whether a city has coastal climate influence.

    This is a climate-based guess, not a true coastline lookup. A real coastal
    test would need a coastline geometry dataset. Here, we treat cities as
    coastal-influenced when they have high humidity and a smaller annual
    temperature range, both common near large bodies of water.
    """
    humidity = row["humidity"]
    temperature_range = row["temperature_range"]
    precipitation = row["precipitation"]

    return bool(
        (humidity >= 72 and temperature_range <= 38)
        or (humidity >= 78 and temperature_range <= 45 and precipitation >= 700)
    )


def score_forest_likelihood(row, biome):
    """
    Estimate forest likelihood on a 0-100 scale.

    More rain and humidity increase the score. Very dry climates, desert
    biomes, and very high heating demand reduce it.
    """
    precipitation = row["precipitation"]
    humidity = row["humidity"]
    heating_degree_days = row["heating_degree_days"]

    score = 0

    if precipitation >= 700:
        score += 35
    elif precipitation >= 500:
        score += 20
    elif precipitation >= 300:
        score += 10

    if humidity >= 75:
        score += 30
    elif humidity >= 65:
        score += 20
    elif humidity >= 55:
        score += 10

    if biome in [
        "temperate_forest",
        "boreal_forest",
        "subtropical_forest",
        "tropical_rainforest",
        "tropical_seasonal_forest",
    ]:
        score += 30
    elif biome == "mixed_grassland_woodland":
        score += 15

    if heating_degree_days > 5000:
        score -= 20
    if biome in ["desert", "semi_arid_steppe", "tundra"]:
        score -= 25

    return max(0, min(100, score))


def score_agriculture_likelihood(row, biome):
    """
    Estimate agriculture likelihood on a 0-100 scale.

    This is about broad climate suitability, not soil quality, irrigation,
    slope, policy, or existing land use.
    """
    precipitation = row["precipitation"]
    humidity = row["humidity"]
    solar_radiation = row["solar_radiation"]
    heating_degree_days = row["heating_degree_days"]

    score = 0

    if 500 <= precipitation <= 1400:
        score += 35
    elif 300 <= precipitation < 500 or 1400 < precipitation <= 2000:
        score += 20
    elif precipitation > 2000:
        score += 10

    if 45 <= humidity <= 80:
        score += 25
    elif 35 <= humidity < 45 or 80 < humidity <= 90:
        score += 10

    if 12 <= solar_radiation <= 20:
        score += 20
    elif 9 <= solar_radiation < 12 or 20 < solar_radiation <= 24:
        score += 10

    if heating_degree_days < 3500:
        score += 15
    elif heating_degree_days < 5000:
        score += 5

    if biome in ["desert", "tundra", "boreal_forest"]:
        score -= 25
    elif biome in ["temperate_grassland", "mixed_grassland_woodland"]:
        score += 10

    return max(0, min(100, score))


def create_ecological_profile(row):
    """Create one ecological profile row for one city."""
    biome = calculate_biome(row)

    return {
        "city": row["city"],
        "country": row["country"],
        "biome": biome,
        "latitude_band": calculate_latitude_band(row["lat"]),
        "coastal": calculate_coastal(row),
        "forest_likelihood": score_forest_likelihood(row, biome),
        "agriculture_likelihood": score_agriculture_likelihood(row, biome),
    }


def create_ecological_profiles(climate_profiles):
    """Create ecological profiles for all cities in the input dataframe."""
    ecological_rows = []

    for _, row in climate_profiles.iterrows():
        ecological_rows.append(create_ecological_profile(row))

    return pd.DataFrame(ecological_rows)


def main():
    """Read climate profiles, add ecological context, and export a CSV."""
    climate_profiles = pd.read_csv(INPUT_FILE)
    ecological_profiles = create_ecological_profiles(climate_profiles)

    ecological_profiles.to_csv(OUTPUT_FILE, index=False)

    print(f"Saved ecological profiles: {OUTPUT_FILE}")
    print(f"Rows exported: {len(ecological_profiles)}")


if __name__ == "__main__":
    main()
