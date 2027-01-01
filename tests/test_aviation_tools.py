import pytest

import agentkit.tools  # noqa: F401  registers the tools
from agentkit.harness.registry import default_registry
from agentkit.tools.aviation import convert, haversine_nm, render_metar, render_states, render_taf

METAR = {
    "icaoId": "EHAM", "reportTime": "2027-01-01 14:25:00", "fltCat": "MVFR", "wdir": 240, "wspd": 18, "wgst": 28, "visib": 6,
    "temp": 7.0, "dewp": 5.0, "altim": 1008.6, "clouds": [{"cover": "BKN", "base": 1800}, {"cover": "OVC", "base": 3000}],
    "wxString": "-RA", "rawOb": "EHAM 011425Z 24018G28KT 9999 -RA BKN018 OVC030 07/05 Q1009",
}


def test_render_metar_and_taf():
    text = render_metar(METAR)
    assert text.startswith("EHAM 2027-01-01 14:25:00 · category MVFR · wind 240° 18 kt gusting 28 kt · visibility 6 sm")
    assert "temp 7.0 °C dew point 5.0 °C" in text and "QNH 1009 hPa" in text and "clouds BKN@1800 ft, OVC@3000 ft" in text
    assert text.endswith("RAW: EHAM 011425Z 24018G28KT 9999 -RA BKN018 OVC030 07/05 Q1009")
    assert render_metar({"icaoId": "XXXX"}) == "XXXX\nRAW:"
    taf = render_taf({"icaoId": "EHAM", "issueTime": "2027-01-01 11:30:00", "validTimeFrom": 1, "validTimeTo": 2, "rawTAF": "TAF EHAM 011130Z 0112/0218 24015KT 9999"})
    assert taf.startswith("EHAM TAF issued 2027-01-01 11:30:00 valid 1 to 2") and taf.endswith("RAW: TAF EHAM 011130Z 0112/0218 24015KT 9999")


def test_render_states_sorts_filters_and_converts():
    payload = {
        "time": 1798800000,
        "states": [
            ["484a1b", "KLM1234 ", "Kingdom of the Netherlands", 1, 1, 4.76, 52.31, 0.0, True, 5.0, 90.0, 0.0, None, 0.0, "1000", False, 0, 0],
            ["3c6444", "DLH9AB  ", "Germany", 1, 1, 5.10, 52.00, 10972.8, False, 230.0, 180.0, 0.0, None, 11200.0, "2221", False, 0, 0],
            ["4ca123", "KLM56   ", "Kingdom of the Netherlands", 1, 1, 4.50, 52.50, 1828.8, False, 120.0, 45.0, -5.2, None, 1900.0, "4011", False, 0, 0],
        ],
    }
    text = render_states(payload)
    lines = text.splitlines()
    assert lines[0] == "OpenSky snapshot at 2027-01-01 10:40:00Z: 3 aircraft"
    assert lines[2].startswith("DLH9AB") and " 360 " in lines[2] and "  447 " in lines[2]  # FL360, 230 m/s = 447 kt
    assert lines[3].startswith("KLM56") and lines[4].startswith("KLM1234") and lines[4].endswith("ground")
    only_klm = render_states(payload, callsign_prefix="klm")
    assert "2 aircraft with callsign KLM*" in only_klm and "DLH9AB" not in only_klm
    assert render_states({"time": None, "states": []}) == "OpenSky snapshot at ?: 0 aircraft."


def test_conversions_and_great_circle():
    assert round(convert(250, "kt", "km/h")) == 463
    assert round(convert(35000, "ft", "FL")) == 350 and round(convert(350, "FL", "m")) == 10668
    assert round(convert(10, "nm", "km"), 2) == 18.52 and round(convert(100, "km/h", "m/s"), 2) == 27.78
    assert convert(20, "C", "F") == 68 and round(convert(50, "F", "C"), 1) == 10.0
    with pytest.raises(ValueError):
        convert(1, "kt", "ft")
    nm, brg = haversine_nm(52.3086, 4.7639, 49.0097, 2.5479)  # Schiphol to Paris CDG
    assert 213 < nm < 217 and 195 < brg < 215
    assert haversine_nm(0, 0, 0, 0) == (0.0, 0.0)


def test_tools_answer_without_network_for_local_work():
    res = default_registry.call("aviation_convert", {"value": 250, "from_unit": "kt", "to_unit": "km/h"})
    assert res.content == "250 kt = 463.00 km/h"
    assert "cannot convert" in default_registry.call("aviation_convert", {"value": 1, "from_unit": "kt", "to_unit": "m"}).content
    res = default_registry.call("great_circle", {"lat1": 52.3086, "lon1": 4.7639, "lat2": 49.0097, "lon2": 2.5479, "groundspeed_kt": 430})
    assert res.content.startswith("distance 21") and "km), initial true bearing 2" in res.content and "0 h 30 min at 430 kt" in res.content
    assert "lamin < lamax" in default_registry.call("opensky_states", {"lamin": 53, "lomin": 4, "lamax": 52, "lomax": 5}).content
    assert "too large" in default_registry.call("opensky_states", {"lamin": 30, "lomin": -20, "lamax": 60, "lomax": 30}).content
    assert default_registry.call("metar_taf", {"stations": " , "}).content == "Give at least one ICAO station id."
    specs = {s.name: s for s in default_registry.specs(["metar_taf", "station_info", "opensky_states", "aviation_convert", "great_circle"])}
    assert all(s.read_only for s in specs.values()) and "lamin" in specs["opensky_states"].parameters["properties"]
