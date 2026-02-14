Toy Housing Price Dataset
========================
n = 300

True underlying model (before noise):
rent = 500 
    + 1.1 * living_area_sqft 
    + 180 * bedrooms 
    + (-55) * distance_to_campus_mi 
    + (-2.0) * age_years 
    + 220 * renovated 
    + 8 * floor 
    + 160 * neighborhood_quality
    + 300 * max(0, bedrooms - living_area_sqft/500)

Noise: Normal(0, 120 + 0.05*living_area_sqft) to create heteroscedasticity.

Columns:
- living_area_sqft (int)
- bedrooms (float)
- distance_to_campus_mi (float)
- age_years (int)
- renovated (0/1)
- floor (int)
- neighborhood_quality (1-5)
- rent_usd (int)

Train/test split used 75%/25%. Model fit by OLS via numpy.linalg.lstsq.
R^2 (test): 0.900
MAE (test): $119.14
