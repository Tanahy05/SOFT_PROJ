# Dataset choice for the Smart HVAC project

## Recommended: UCI "Appliances Energy Prediction" (energydata_complete.csv)
- Source: https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction
  (file downloaded from the original author's mirror: github.com/LuisM78/Appliances-energy-prediction-data)
- License: CC BY 4.0. Cite: Candanedo, Feldheim, Deramaix (2017), "Data driven prediction models of energy use of appliances in a low-energy house", Energy and Buildings 140.
- Real low-energy house in Belgium, 2016-01-11 17:00 to 2016-05-27 18:00.
- 19,735 rows x 29 columns, a strict 10-minute interval, 0 missing values, 0 duplicate timestamps (checked).

### Columns
| Column | Meaning |
|---|---|
| date | timestamp (10 min) |
| T1..T9, RH_1..RH_9 | indoor temp (C) / humidity (%): T1 kitchen, T2 living room, T3 laundry, T4 office, T5 bathroom, T7 ironing room, T8 teen room, T9 parents room |
| T6, RH_6 | outside, north side of the building |
| T_out, RH_out, Press_mm_hg, Windspeed, Visibility, Tdewpoint | weather station (Chievres airport) |
| Appliances, lights | energy use in Wh per 10 min (lights is a rough occupancy proxy) |
| rv1, rv2 | random noise columns, drop them |

Not included: real occupancy and HVAC on/off. Use `lights` as an occupancy proxy and let the fuzzy controller produce the HVAC level (it is the output, so it is not needed as data).

### Suggested NN setup
- Target: T2 (living room) at t+3 steps = 30 minutes ahead (t+2 = 20 min also fine; 15 min is not on the 10-min grid).
- Inputs: last 6 lags (1 hour) of T2 and RH_2, current T_out, RH_out, lights, plus hour-of-day as sin/cos.
- Split chronologically (e.g. first 70% train, next 15% val, last 15% test), no shuffling across time. Normalise with train-set min/max.
- Baseline to beat: "temperature stays the same" (persistence) gives MAE 0.10 C at 20 min and 0.15 C at 30 min on T2. Predicting the change (T(t+3) - T(t)) instead of the absolute value usually helps a small NN.
- T2 stats: mean 20.3 C, range 16.1 to 29.9 C. Correlation of T2 with T_out is 0.79.

## Fallback: UCI SML2010
- https://archive.ics.uci.edu/dataset/274/sml2010, CC BY 4.0.
- Built for indoor temperature forecasting: about 40 days, 4,137 rows, 15-minute interval. Indoor temperature, CO2, humidity and lighting for two rooms, outdoor weather, sun irradiance, plus "enthalpic motor" (ventilation) signals.
- Pros: 15-min grid matches a 15/30-min horizon and it has ventilation signals. Cons: about 5x smaller, the page says values may be missing, and it was not downloaded here (the UCI site is blocked from this environment). Download it by hand from the link if needed.

## If neither works
Simulate a single room with a first-order thermal model:
T[t+1] = T[t] + dt*( (T_out[t]-T[t])/tau + k_hvac*u[t] + k_occ*occ[t] ) + noise, with T_out a daily sine wave. That gives unlimited data with an HVAC input, but it is synthetic.
