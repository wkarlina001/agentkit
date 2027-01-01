"""Aviation tools: weather (METAR/TAF), station lookup, live traffic (OpenSky), units and distances.

Weather and stations come from aviationweather.gov (NOAA, no key). Traffic comes from the
OpenSky Network REST API, anonymous by default (a few hundred requests a day, 10 s resolution);
set OPENSKY_CLIENT_ID and OPENSKY_CLIENT_SECRET for an account's higher limits. Conversions
and great-circle maths are local.
"""

from __future__ import annotations

import math
import os
import time
from typing import Annotated, Any

import httpx
from pydantic import Field

from ..harness.registry import tool

AWC = "https://aviationweather.gov/api/data"
OPENSKY = "https://opensky-network.org/api"
OPENSKY_TOKEN_URL = "https://auth.opensky-network.org/auth/realms/opensky-network/protocol/openid-connect/token"
HEADERS = {"User-Agent": "agentkit/0.1 (local research tools)", "Accept": "application/json"}

# ------------------------------------------------------------------ weather


def _get_json(url: str, params: dict[str, Any], headers: dict[str, str] | None = None, timeout: float = 20.0) -> Any:
    with httpx.Client(timeout=timeout, headers={**HEADERS, **(headers or {})}, follow_redirects=True) as client:
        r = client.get(url, params=params)
        r.raise_for_status()
        return r.json()


def render_metar(obs: dict[str, Any]) -> str:
    parts = [f"{obs.get('icaoId', '?')} {obs.get('reportTime') or obs.get('obsTime', '')}".strip()]
    if obs.get("fltCat"):
        parts.append(f"category {obs['fltCat']}")
    wind = ""
    if obs.get("wdir") is not None and obs.get("wspd") is not None:
        wind = f"wind {obs['wdir']}° {obs['wspd']} kt" + (f" gusting {obs['wgst']} kt" if obs.get("wgst") else "")
    if wind:
        parts.append(wind)
    if obs.get("visib") is not None:
        parts.append(f"visibility {obs['visib']} sm")
    if obs.get("temp") is not None:
        parts.append(f"temp {obs['temp']} °C" + (f" dew point {obs['dewp']} °C" if obs.get("dewp") is not None else ""))
    if obs.get("altim") is not None:
        parts.append(f"QNH {round(float(obs['altim']))} hPa")
    clouds = obs.get("clouds") or []
    if clouds:
        parts.append("clouds " + ", ".join(f"{c.get('cover', '')}{'@' + str(c['base']) + ' ft' if c.get('base') is not None else ''}" for c in clouds))
    if obs.get("wxString"):
        parts.append(f"weather {obs['wxString']}")
    line = " · ".join(parts)
    return f"{line}\nRAW: {obs.get('rawOb', '')}".strip()


def render_taf(taf: dict[str, Any]) -> str:
    head = f"{taf.get('icaoId', '?')} TAF issued {taf.get('issueTime', '')} valid {taf.get('validTimeFrom', '')} to {taf.get('validTimeTo', '')}"
    return f"{head}\nRAW: {taf.get('rawTAF', '')}".strip()


@tool(read_only=True)
def metar_taf(
    stations: Annotated[str, Field(description="ICAO station ids, comma-separated, e.g. EHAM,LFPG")],
    include_taf: Annotated[bool, Field(description="Also fetch the TAF forecast")] = True,
    hours: Annotated[int, Field(description="Hours of METAR history (1 = latest only)", ge=1, le=24)] = 1,
) -> str:
    """Current METAR (and TAF) for airports, decoded plus raw text, from aviationweather.gov."""
    ids = ",".join(s.strip().upper() for s in stations.split(",") if s.strip())
    if not ids:
        return "Give at least one ICAO station id."
    out: list[str] = []
    try:
        metars = _get_json(f"{AWC}/metar", {"ids": ids, "format": "json", "hours": hours})
    except Exception as e:  # noqa: BLE001
        return f"METAR fetch failed: {type(e).__name__}: {e}"
    if not metars:
        out.append(f"No METAR returned for {ids} (unknown station, or no recent report).")
    for obs in metars if isinstance(metars, list) else []:
        out.append(render_metar(obs))
    if include_taf:
        try:
            tafs = _get_json(f"{AWC}/taf", {"ids": ids, "format": "json"})
            for taf in tafs if isinstance(tafs, list) else []:
                out.append(render_taf(taf))
            if not tafs:
                out.append("No TAF returned.")
        except Exception as e:  # noqa: BLE001
            out.append(f"TAF fetch failed: {type(e).__name__}: {e}")
    out.append("Source: aviationweather.gov · times are UTC · visibility in statute miles, wind in knots, cloud bases in feet AGL")
    return "\n\n".join(out)


@tool(read_only=True)
def station_info(
    stations: Annotated[str, Field(description="ICAO ids, comma-separated, e.g. EHAM,EGLL")],
) -> str:
    """Airport/station facts: name, country, IATA code, latitude, longitude, elevation (aviationweather.gov)."""
    ids = ",".join(s.strip().upper() for s in stations.split(",") if s.strip())
    try:
        rows = _get_json(f"{AWC}/stationinfo", {"ids": ids, "format": "json"})
    except Exception as e:  # noqa: BLE001
        return f"station lookup failed: {type(e).__name__}: {e}"
    if not rows:
        return f"No station found for {ids}."
    lines = []
    for r in rows:
        elev = r.get("elev")
        elev_txt = f"{elev} m ({round(float(elev) * 3.28084)} ft)" if elev is not None else "?"
        lines.append(
            f"{r.get('icaoId', '?')} ({r.get('iataId') or '-'}): {r.get('site', '?')}, {r.get('state') or ''} {r.get('country', '')}".replace(" ,", ",")
            + f" · lat {r.get('lat')} lon {r.get('lon')} · elevation {elev_txt}"
        )
    return "\n".join(lines)


# ------------------------------------------------------------------ traffic

_STATE_FIELDS = ["icao24", "callsign", "origin_country", "time_position", "last_contact", "lon", "lat", "baro_altitude", "on_ground",
                 "velocity", "true_track", "vertical_rate", "sensors", "geo_altitude", "squawk", "spi", "position_source", "category"]

_token_cache: dict[str, Any] = {}


def _opensky_headers() -> dict[str, str]:
    cid, secret = os.environ.get("OPENSKY_CLIENT_ID"), os.environ.get("OPENSKY_CLIENT_SECRET")
    if not cid or not secret:
        return {}
    if _token_cache.get("expires", 0) > time.time() + 30:
        return {"Authorization": f"Bearer {_token_cache['token']}"}
    with httpx.Client(timeout=20) as client:
        r = client.post(OPENSKY_TOKEN_URL, data={"grant_type": "client_credentials", "client_id": cid, "client_secret": secret})
        r.raise_for_status()
        data = r.json()
    _token_cache.update(token=data["access_token"], expires=time.time() + int(data.get("expires_in", 1800)))
    return {"Authorization": f"Bearer {_token_cache['token']}"}


def render_states(payload: dict[str, Any], *, callsign_prefix: str = "", limit: int = 40) -> str:
    states = payload.get("states") or []
    rows = [dict(zip(_STATE_FIELDS, s)) for s in states]
    if callsign_prefix:
        rows = [r for r in rows if (r.get("callsign") or "").strip().upper().startswith(callsign_prefix.upper())]
    rows.sort(key=lambda r: (r.get("on_ground") is True, -(r.get("baro_altitude") or 0)))
    stamp = payload.get("time")
    when = time.strftime("%Y-%m-%d %H:%M:%SZ", time.gmtime(stamp)) if stamp else "?"
    head = f"OpenSky snapshot at {when}: {len(rows)} aircraft" + (f" with callsign {callsign_prefix.upper()}*" if callsign_prefix else "")
    if not rows:
        return head + "."
    lines = [head, "callsign  country          lat      lon      alt_m   FL   gs_kt  trk  vs_m/s  squawk"]
    for r in rows[:limit]:
        alt = r.get("baro_altitude")
        fl = f"{round(alt * 3.28084 / 100):>3}" if alt is not None else "  -"
        gs = r.get("velocity")
        lines.append(
            f"{(r.get('callsign') or '').strip():<8}  {(r.get('origin_country') or '')[:15]:<15}  "
            f"{(r.get('lat') or 0):7.3f}  {(r.get('lon') or 0):8.3f}  {alt if alt is not None else '-':>6}  {fl}  "
            f"{round(gs * 1.943844) if gs is not None else '-':>5}  {round(r.get('true_track') or 0):>3}  {r.get('vertical_rate') if r.get('vertical_rate') is not None else '-':>6}  {r.get('squawk') or '-'}"
            + ("  ground" if r.get("on_ground") else "")
        )
    if len(rows) > limit:
        lines.append(f"... {len(rows) - limit} more not shown")
    lines.append("alt_m is barometric altitude in metres; gs converted from m/s to knots; positions may lag up to 10 s")
    return "\n".join(lines)


@tool(read_only=True)
def opensky_states(
    lamin: Annotated[float, Field(description="South latitude of the bounding box", ge=-90, le=90)],
    lomin: Annotated[float, Field(description="West longitude", ge=-180, le=180)],
    lamax: Annotated[float, Field(description="North latitude", ge=-90, le=90)],
    lomax: Annotated[float, Field(description="East longitude", ge=-180, le=180)],
    callsign_prefix: Annotated[str, Field(description="Only callsigns starting with this, e.g. KLM")] = "",
    limit: Annotated[int, Field(description="Rows to show", ge=1, le=200)] = 40,
) -> str:
    """Aircraft currently airborne in a lat/lon box (OpenSky Network live state vectors). Keep the box small: a 2x2 degree box around an airport is plenty."""
    if lamin >= lamax or lomin >= lomax:
        return "Bounding box must have lamin < lamax and lomin < lomax."
    if (lamax - lamin) * (lomax - lomin) > 100:
        return "Bounding box too large for the anonymous API (keep it under about 10x10 degrees)."
    try:
        data = _get_json(f"{OPENSKY}/states/all", {"lamin": lamin, "lomin": lomin, "lamax": lamax, "lomax": lomax}, headers=_opensky_headers(), timeout=30)
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 429:
            return "OpenSky rate limit reached (anonymous quota). Try again later or set OPENSKY_CLIENT_ID / OPENSKY_CLIENT_SECRET."
        return f"OpenSky request failed: HTTP {e.response.status_code}"
    except Exception as e:  # noqa: BLE001
        return f"OpenSky request failed: {type(e).__name__}: {e}"
    return render_states(data or {}, callsign_prefix=callsign_prefix, limit=limit)


# ------------------------------------------------------------- units & maths

_SPEED = {"kt": 1.0, "kts": 1.0, "knot": 1.0, "knots": 1.0, "km/h": 0.539957, "kmh": 0.539957, "kph": 0.539957, "m/s": 1.943844, "mps": 1.943844, "mph": 0.868976}
_LENGTH_M = {"m": 1.0, "meter": 1.0, "metre": 1.0, "meters": 1.0, "metres": 1.0, "km": 1000.0, "ft": 0.3048, "feet": 0.3048, "foot": 0.3048,
             "nm": 1852.0, "nmi": 1852.0, "sm": 1609.344, "mi": 1609.344, "mile": 1609.344, "miles": 1609.344, "fl": 30.48}


def convert(value: float, from_unit: str, to_unit: str) -> float:
    f, t = from_unit.strip().lower(), to_unit.strip().lower()
    if f in _SPEED and t in _SPEED:
        return value * _SPEED[f] / _SPEED[t]
    if f in _LENGTH_M and t in _LENGTH_M:
        return value * _LENGTH_M[f] / _LENGTH_M[t]
    if {f, t} <= {"c", "°c", "f", "°f"}:
        if f.endswith("c") and t.endswith("f"):
            return value * 9 / 5 + 32
        if f.endswith("f") and t.endswith("c"):
            return (value - 32) * 5 / 9
        return value
    raise ValueError(f"cannot convert {from_unit} to {to_unit}")


@tool(read_only=True)
def aviation_convert(
    value: Annotated[float, Field(description="The number to convert")],
    from_unit: Annotated[str, Field(description="kt, km/h, m/s, mph · m, km, ft, FL, nm, sm · C, F")],
    to_unit: Annotated[str, Field(description="Target unit from the same family")],
) -> str:
    """Convert aviation units: speeds (kt, km/h, m/s, mph), lengths and altitudes (m, km, ft, FL, nm, sm), temperature (C, F)."""
    try:
        out = convert(value, from_unit, to_unit)
    except ValueError as e:
        return str(e)
    return f"{value:g} {from_unit} = {out:,.2f} {to_unit}"


def haversine_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> tuple[float, float]:
    """(distance in nautical miles, initial true bearing in degrees)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    dist_km = 2 * 6371.0088 * math.asin(math.sqrt(a))
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    bearing = (math.degrees(math.atan2(y, x)) + 360) % 360
    return dist_km / 1.852, bearing


@tool(read_only=True)
def great_circle(
    lat1: Annotated[float, Field(description="Start latitude (decimal degrees)")],
    lon1: Annotated[float, Field(description="Start longitude")],
    lat2: Annotated[float, Field(description="End latitude")],
    lon2: Annotated[float, Field(description="End longitude")],
    groundspeed_kt: Annotated[float | None, Field(description="If given, also return the flight time at this ground speed")] = None,
) -> str:
    """Great-circle distance (nm and km) and initial true bearing between two points; optional time at a ground speed."""
    nm, brg = haversine_nm(lat1, lon1, lat2, lon2)
    text = f"distance {nm:,.1f} nm ({nm * 1.852:,.1f} km), initial true bearing {brg:.0f}°"
    if groundspeed_kt:
        minutes = nm / groundspeed_kt * 60
        text += f", {int(minutes // 60)} h {int(minutes % 60):02d} min at {groundspeed_kt:g} kt"
    return text
