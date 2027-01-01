---
name: station-brief
description: A quick operational brief for one airport - weather, forecast, facts and current traffic.
agents: [aviation-ops, task-runner]
tags: [aviation, weather, traffic]
---
# Station brief

Order of calls (the first two are independent reads, make them together):
1. `metar_taf` for the station with `include_taf: true`.
2. `station_info` for the same station: name, country, coordinates, elevation.
3. `opensky_states` with a box of about one degree around the coordinates (lat ± 0.5,
   lon ± 0.8 at mid latitudes), only when the question concerns traffic.
4. `now` to state the age of the observation.

Decode the METAR in this order: time and age; flight category; wind (direction, speed, gusts,
and the crosswind component when a runway is named: crosswind = speed × sin(wind − runway
heading)); visibility and weather; ceiling (the lowest BKN or OVC layer); temperature and dew
point (spread under 3 °C means fog risk); QNH. Then the TAF: the next change group that
worsens the category, with its time.

Traffic summary: count airborne, count on the ground, altitude bands (below FL100, FL100 to
FL245, above), the three highest and three lowest, and any squawk 7500/7600/7700.

Answer shape: one line with category, wind, ceiling, QNH and observation age; the raw METAR;
the forecast trend in one line; the traffic summary; "Notes" for anything missing (no TAF,
no coverage, stale observation). Units: knots, feet, hPa, nautical miles; give metres for
elevation in brackets.
