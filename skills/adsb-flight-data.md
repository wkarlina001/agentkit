---
name: adsb-flight-data
description: Cleaning and deriving fields from ADS-B or radar trajectory data (OpenSky-style columns).
agents: [dataset-firstlook, task-runner]
tags: [aviation, trajectories, pandas]
---
# ADS-B and trajectory data

Columns you will usually meet (OpenSky naming in brackets): timestamp (`time`, epoch seconds
UTC), aircraft address (`icao24`, 6 hex chars, lower-case), `callsign` (8 chars, padded with
spaces), `lat`, `lon`, barometric altitude (`baroaltitude`, metres in OpenSky, feet in most
other sources), geometric altitude (`geoaltitude`), `velocity` (ground speed, m/s in OpenSky,
knots elsewhere), `heading` or `track` (degrees true), `vertrate` (m/s), `onground` (bool),
`squawk`.

Cleaning, in order:
1. Timestamps: `pd.to_datetime(df.time, unit="s", utc=True)` for epoch seconds. Sort by
   (`icao24`, time). Report the time span and the median sampling interval.
2. Identifiers: strip the callsign, drop rows with empty callsign only if the question needs
   callsigns. `icao24` identifies the airframe; callsign identifies the flight. One airframe
   can fly several callsigns per day.
3. Split trajectories into flights: within one `icao24`, start a new flight when the gap to
   the previous point exceeds 10 minutes, or when `onground` goes False -> True -> False.
4. Units: check the altitude range before interpreting. Typical cruise is 9,000 to 12,500 m
   (FL300 to FL410); if you see 30,000 to 41,000 the column is in feet. Ground speed: 200 to
   260 m/s in cruise, 400 to 500 kt. Flight level = feet / 100. Report which unit you found.
5. Position sanity: drop `lat` outside [-90, 90] and `lon` outside [-180, 180]; flag jumps of
   more than 50 km between consecutive points of one flight.
6. Derived fields when asked: ground speed from consecutive positions with the haversine
   formula (R = 6371 km), vertical rate from altitude differences, track from bearing.

Report: number of airframes, number of flights after splitting, time span, sampling interval,
units found for altitude and speed, share of rows dropped by each cleaning step.
