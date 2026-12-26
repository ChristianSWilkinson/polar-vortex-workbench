"""Northern Hemisphere CTBTO IMS infrasound stations and metadata.

`follows_vortex` reflects the 2021 seasonal east-minus-west vortex tracking
diagnostic (True = likeness >= 0.7 or partial tracker usable in NH tests;
False = non-tracking stations that drove false alarms in single-station tests).

`t_ground_jan` is the station's mean ground temperature in January 2021 (K, 12 UT,
from weather models), the denominator of c_ratio when the day's own is not given.
"""

from dataclasses import dataclass
from typing import List, Dict


@dataclass(frozen=True)
class Station:
    code: str
    name: str
    lat: float
    lon: float
    follows_vortex: bool
    t_ground_jan: float
    note: str = ""


NH_STATIONS: List[Station] = [
    Station("I18DK", "Qaanaaq, Greenland", 77.48, -69.29, True, 258.0, "Strong SSW tracker"),
    Station("I37NO", "Bardufoss, Norway", 69.07, 18.61, True, 268.0, "Held-out validation; strong Jan 2021 SSW signal"),
    Station("I53US", "Fairbanks, Alaska", 64.88, -147.86, True, 264.0, "Partial seasonal tracker; captures SSW"),
    Station("I43RU", "Dubna, Russia", 56.72, 37.22, False, 266.0, "Does not follow seasonal vortex; high false-alarm rate"),
    Station("I46RU", "Zalesovo, Russia", 53.94, 84.82, False, 257.0, "Does not follow seasonal vortex; high false-alarm rate"),
    Station("I44RU", "Kamchatka, Russia", 53.11, 157.71, True, 264.0, "Follows vortex"),
    Station("I31KZ", "Aktyubinsk, Kazakhstan", 50.41, 58.03, False, 266.0, "Does not follow seasonal vortex; high false-alarm rate"),
    Station("I10CA", "Lac du Bonnet, Canada", 50.20, -96.03, False, 262.0, "High false-alarm rate in Jan 2021"),
    Station("I26DE", "Freyung, Germany", 48.85, 13.72, True, 274.0, "Held-out validation; partial tracker (0.56)"),
    Station("I56US", "Newport, WA, USA", 48.26, -117.13, True, 272.0, "Partial seasonal tracker"),
    Station("I34MN", "Songino, Mongolia", 47.80, 106.41, True, 257.0, "Follows vortex; low false-alarm rate"),
    Station("I45RU", "Ussuriysk, Russia", 44.20, 131.98, True, 261.0, "Follows vortex"),
    Station("I42PT", "Azores, Portugal", 39.04, -28.01, True, 287.0, "Strong Atlantic island tracker"),
    Station("I48TN", "Kasserine, Tunisia", 35.81, 9.32, False, 287.0, "Held-out validation; anti-correlated (-0.34)"),
    Station("I30JP", "Isumi, Japan", 35.31, 140.31, True, 281.0, "Follows vortex"),
    Station("I57US", "Pinon Flat, CA, USA", 33.61, -116.45, True, 282.0, "Follows vortex"),
]

STATION_BY_CODE: Dict[str, Station] = {s.code: s for s in NH_STATIONS}
BEARINGS_8 = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
