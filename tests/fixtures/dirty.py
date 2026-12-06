"""Dirty datasets with known problems, for the cleaning engine (``core/clean``).

Three datasets with nothing in common (customers of a shop, readings of sensors, shipments),
so a rule that only works because it knows one of them shows up as a failure on the others.
Each is built with numpy in vectorized steps, so the same function gives 2,000 rows for a
test and 1 M for ``scripts/bench_clean.py``. A fixed seed gives the same data every time.

Problems are planted at fixed shares (``PLANTED``), so tests can check that they are found and
fixed without relying on the exact random values. Frames come out typed as the Load page
leaves them (``schema.apply_schema``): low-cardinality text becomes ``category``.
"""

import numpy as np
import pandas as pd

from litmetrics.core.schema import apply_schema, infer_schema

# Share of the rows that carry each planted problem.
PLANTED = 0.01
# Day the datasets are "read": dates after it are in the future.
TODAY = pd.Timestamp("2026-11-26")

_FIRST = np.array(["Lucía", "Noa", "Xoán", "María", "Brais", "Uxía", "Antón", "Sara", "Iago",
                   "Carmen", "Martín", "Alba", "Pablo", "Laura", "Diego", "Nerea"])  # fmt: skip
_LAST = np.array(["Souto", "Iglesias", "Vázquez", "Pérez", "Castro", "Rey", "Otero", "Lema",
                  "Barreiro", "Fernández", "Varela", "Rodríguez", "Seoane", "Lago"])  # fmt: skip


def _typed(df: pd.DataFrame) -> pd.DataFrame:
    """``df`` as the Load page leaves it: each column in the dtype of its semantic type."""
    return apply_schema(df, infer_schema(df)).df


def _pick(rng: np.random.Generator, n: int, share: float = PLANTED) -> np.ndarray:
    """Positions of ``share`` of ``n`` rows, at random, without repeats."""
    return rng.choice(n, size=max(1, int(n * share)), replace=False)


def _with_duplicates(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """``df`` with ``PLANTED`` of its rows repeated at the end (duplicate rows)."""
    copies = df.iloc[_pick(rng, len(df))]
    return pd.concat([df, copies], ignore_index=True)


def customers(n: int = 2_000, seed: int = 1) -> pd.DataFrame:
    """Customers of a shop, in Spanish.

    Planted: a column name with spaces (" nombre "), names in capitals and with double
    spaces, cities written several ways and "?" for missing, ages 999 and 150
    (outliers), negative incomes, sign-up dates 1900-01-01 (out of range) and in the future,
    leaving dates before the sign-up (a domain rule between columns), yes/no in five
    spellings, discounts as text with "%", an empty column, a constant column and duplicate
    rows (``PLANTED``).
    """
    rng = np.random.default_rng(seed)
    names = (rng.choice(_FIRST, n) + " " + rng.choice(_LAST, n)).astype(object)
    upper = _pick(rng, n)
    names[upper] = [v.upper() for v in names[upper]]
    spaced = _pick(rng, n)
    names[spaced] = [v.replace(" ", "   ") for v in names[spaced]]
    cities = rng.choice(["A Coruña", "Vigo", "Santiago", "Lugo", "Ourense"], n).astype(object)
    cities[_pick(rng, n)] = "A CORUÑA"
    cities[_pick(rng, n)] = "a coruna"
    cities[_pick(rng, n)] = "Vigo "
    cities[_pick(rng, n)] = "?"
    age = rng.integers(18, 90, n).astype("float64")
    age[_pick(rng, n)] = 999
    age[_pick(rng, n, PLANTED / 2)] = 150
    income = np.round(rng.lognormal(10.2, 0.4, n), 2)
    income[_pick(rng, n, PLANTED / 2)] = -1
    signup = pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 3_600, n), unit="D")
    signup = signup.to_numpy().copy()
    signup[_pick(rng, n)] = np.datetime64("1900-01-01")
    signup[_pick(rng, n, PLANTED / 2)] = np.datetime64("2031-05-12")
    leave = signup + pd.to_timedelta(rng.integers(30, 2_000, n), unit="D").to_numpy()
    leave[rng.random(n) < 0.6] = np.datetime64("NaT", "us")  # still customers
    before = _pick(rng, n)
    leave[before] = signup[before] - np.timedelta64(10, "D")
    accepts = rng.choice(["sí", "no", "Si", "N", "yes"], n)
    discount = rng.choice(["0", "5%", "10%", "15 %", "20"], n)
    df = pd.DataFrame({
        "id_cliente": np.arange(1, n + 1),
        " nombre ": names.astype("str"),
        "ciudad": cities.astype("str"),
        "edad": age,
        "ingresos": income,
        "fecha_alta": signup,
        "fecha_baja": leave,
        "acepta_publicidad": accepts,
        "descuento": discount,
        "notas": pd.Series([None] * n, dtype="str"),
        "version_formulario": "v2",
    })  # fmt: skip
    return _typed(_with_duplicates(df, rng))


def sensors(n: int = 2_000, seed: int = 2) -> pd.DataFrame:
    """Readings of environmental sensors, in English.

    Planted: temperatures -999 (negative) and 3 % missing, humidity over 100 (a domain rule
    between 0 and 100), battery states in several cases and with spaces, "n/a" for no status,
    readings in the future, and duplicate rows (``PLANTED``).
    """
    rng = np.random.default_rng(seed)
    sensor = np.char.add("S", np.char.zfill(rng.integers(1, 200, n).astype(str), 3))
    time = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 600 * 24, n), unit="h")
    time = time.to_numpy().copy()
    time[_pick(rng, n, PLANTED / 2)] = np.datetime64("2030-01-01T00:00")
    temperature = np.round(rng.normal(20, 5, n), 1)
    temperature[_pick(rng, n)] = -999
    temperature[_pick(rng, n, 0.03)] = np.nan
    humidity = np.round(rng.uniform(20, 95, n), 1)
    humidity[_pick(rng, n)] = 120.0
    battery = rng.choice(["OK", "LOW"], n, p=[0.9, 0.1]).astype(object)
    battery[_pick(rng, n)] = "ok"
    battery[_pick(rng, n)] = " Ok"
    status = rng.choice(["running", "idle"], n).astype(object)
    status[_pick(rng, n)] = "n/a"
    df = pd.DataFrame({
        "sensor": sensor,
        "read_at": time,
        "temperature_c": temperature,
        "humidity_pct": humidity,
        "battery": battery.astype("str"),
        "status": status.astype("str"),
    })  # fmt: skip
    return _typed(_with_duplicates(df, rng))


def shipments(n: int = 2_000, seed: int = 3) -> pd.DataFrame:
    """Shipments of a parcel company, mixed Spanish and English.

    Planted: unique order codes, weights with large outliers, countries in several spellings,
    costs as text with "€", delivery before shipping (a domain rule between columns), urgent
    as "true"/"false"/"1"/"0", and duplicate rows (``PLANTED``).
    """
    rng = np.random.default_rng(seed)
    code = np.char.add("PED-", np.char.zfill(np.arange(1, n + 1).astype(str), 7))
    weight = np.round(rng.lognormal(1.0, 0.6, n), 2)
    weight[_pick(rng, n, PLANTED / 2)] = 9_000.0
    country = rng.choice(["España", "Portugal", "Francia"], n).astype(object)
    country[_pick(rng, n)] = "españa"
    country[_pick(rng, n)] = "ESPAÑA"
    sent = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 600, n), unit="D")
    sent = sent.to_numpy()
    delivered = sent + pd.to_timedelta(rng.integers(1, 10, n), unit="D").to_numpy()
    early = _pick(rng, n)
    delivered[early] = sent[early] - np.timedelta64(2, "D")
    cost = np.char.add(np.round(rng.uniform(3, 60, n), 2).astype(str), " €")
    urgent = rng.choice(["true", "false", "1", "0"], n)
    df = pd.DataFrame({
        "order": code,
        "weight_kg": weight,
        "country": country.astype("str"),
        "shipped": sent,
        "delivered": delivered,
        "cost": cost,
        "urgent": urgent,
    })  # fmt: skip
    return _typed(_with_duplicates(df, rng))


# Every dirty dataset by name, for tests that run on all of them.
DATASETS = {"customers": customers, "sensors": sensors, "shipments": shipments}
