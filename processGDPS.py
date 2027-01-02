import os
import shutil
import datetime
import glob
import json
import math
import sys
import re
import time
import random
import threading
import contextlib
import functools
import concurrent.futures
import requests
import numpy as np
import xarray as xr
import cv2
import contourpy
import gzip
import struct
import diagnostics as diag 

os.environ["GDAL_NUM_THREADS"] = "ALL_CPUS"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# Optional manual override (leave None for automatic live schedule / CLI args)
TARGET_DATE = None
TARGET_RUN = None

# ECCC GDPS-AI 15km (0.15 deg, 2400x1201): 00z & 12z runs, 3-hourly out to 240h (81 steps).
FORECAST_STEPS = list(range(0, 241, 3))
CHUNK_SIZE = 10

# Build 8 fixed immutable chunks: chunks 0..6 have 10 steps, final chunk 7 has 11 steps (F210..F240)
CHUNK_DEFINITIONS = [
    FORECAST_STEPS[i:i + CHUNK_SIZE] for i in range(0, 70, CHUNK_SIZE)
] + [FORECAST_STEPS[70:]]

MODEL_NAME = "gdps"
HF_DATASET_REPO = "PhillyWeatherGuy/baroclinic-gdps-data"
CLIM_HF_REPO = "PhillyWeatherGuy/baroclinic-climatology"
CLIM_CACHE_DIR = os.path.join("/tmp", "baroclinic_clim_cache")
CONFIG_FILE_PATH = os.path.join("config", "parametersGDPS.json")

# Live Datamart polling & fault-tolerance settings (all overridable via env vars)
GDPS_POLL_INTERVAL_SEC = int(os.environ.get("GDPS_POLL_INTERVAL_SEC", "20"))
GDPS_INITIAL_WAIT_SEC = int(os.environ.get("GDPS_INITIAL_WAIT_SEC", "2400"))     # 40 min for F000
GDPS_STALL_TIMEOUT_SEC = int(os.environ.get("GDPS_STALL_TIMEOUT_SEC", "1200"))   # 20 min if Datamart stalls
GDPS_GAP_SKIP_SEC = int(os.environ.get("GDPS_GAP_SKIP_SEC", "900"))              # 15 min for single missing hour
MAX_DOWNLOAD_WORKERS = int(os.environ.get("MAX_WORKERS", "12"))
GZIP_LEVEL = 6
GZIP_THREADS = 4

CONTOUR_COORD_SCALE = 1000
CONTOUR_FORMAT = "CTV2"
INT16_MAX = 32767

_CLIM_LOCK = threading.Lock()
CLIMATOLOGY_CACHE = {}

_SESSION_LOCAL = threading.local()

# Params whose Datamart tokens may legitimately not exist at F000 (analysis hour)
ZERO_AT_F000_PARAMS = {
    "asnow", "asnow_6h", "asnow_24h", "asnow_48h",
    "kuchera", "kuchera_6h", "kuchera_24h", "kuchera_48h",
    "fzra", "fzra_6h", "fzra_24h", "fzra_48h",
    "tp", "tp_6h", "tp_24h",
    "tp_5d_anom", "tp_7d_anom", "tp_10d_anom",
}
SKIP_IF_MISSING_F000_PARAMS = {"prate", "tcc", "gust10", "max_gust10"}

# Core analysis tokens that prove a PT000H directory has finished populating
F000_ANCHOR_TOKENS = {"AirTemp_AGL-2m", "Pressure_MSL", "GeopotentialHeight_IsbL-0500"}

# ---------------------------------------------------------------------------
# Timing instrumentation
# ---------------------------------------------------------------------------
TIMINGS = {}
_T_LOCK = threading.Lock()


@contextlib.contextmanager
def tm(key):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        dt = time.perf_counter() - t0
        with _T_LOCK:
            t = TIMINGS.setdefault(key, [0.0, 0])
            t[0] += dt
            t[1] += 1


def timed(key):
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*a, **k):
            with tm(key):
                return fn(*a, **k)
        return wrapper
    return deco


def _get_session():
    sess = getattr(_SESSION_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.headers.update({"User-Agent": "BaroClinic-GDPS-Pipeline/1.0"})
        _SESSION_LOCAL.session = sess
    return sess


def _gzip_to_file(path, raw_bytes):
    with open(path, "wb") as f:
        f.write(gzip.compress(raw_bytes, compresslevel=GZIP_LEVEL))


def load_all_parameter_configs():
    if os.path.exists(CONFIG_FILE_PATH):
        with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as f:
            return json.load(f).get("parameters", {})
    raise FileNotFoundError(f"Config not found: {CONFIG_FILE_PATH}")


def resolve_run_cycle(custom_run=None, custom_date=None):
    if custom_run and custom_date:
        return str(custom_run).zfill(2), str(custom_date)
    if TARGET_DATE and TARGET_RUN:
        return str(TARGET_RUN).zfill(2), str(TARGET_DATE)

    now_utc = datetime.datetime.now(datetime.timezone.utc)
    # GDPS runs twice daily (00z and 12z); Datamart starts posting ~03:20 UTC and ~15:20 UTC
    if now_utc.hour >= 15:
        return "12", now_utc.strftime("%Y%m%d")
    elif now_utc.hour >= 3:
        return "00", now_utc.strftime("%Y%m%d")
    else:
        return "12", (now_utc - datetime.timedelta(days=1)).strftime("%Y%m%d")


def isbl(prefix, lvl):
    return f"{prefix}_IsbL-{int(lvl):04d}"


# ---------------------------------------------------------------------------
# Contours: vectorized extraction + CTV2 binary packing
# ---------------------------------------------------------------------------

def _pack_level(cont_gen, level):
    pts_list, off_list = cont_gen.lines(level)
    pts, off = pts_list[0], off_list[0]
    if pts is None or off is None or len(off) < 2:
        return None

    off = off.astype(np.intp)
    lens = np.diff(off)
    starts = off[:-1]

    x = np.minimum(pts[:, 0], 180.0)
    seam = (np.maximum.reduceat(x, starts) < -179.99) | (np.minimum.reduceat(x, starts) > 179.99)

    q = np.empty((len(pts), 2), dtype=np.int32)
    q[:, 0] = np.rint(x * CONTOUR_COORD_SCALE)
    q[:, 1] = np.rint(pts[:, 1] * CONTOUR_COORD_SCALE)

    keep_line = ~seam
    if not keep_line.all():
        q = q[np.repeat(keep_line, lens)]
        lens = lens[keep_line]
    if len(lens) == 0:
        return None

    n = len(q)
    is_start = np.zeros(n, dtype=bool)
    is_start[np.cumsum(lens) - lens] = True

    if n > 1:
        is_start[1:] |= (np.abs(np.diff(q, axis=0)) > INT16_MAX).any(axis=1)

    seg_starts = np.flatnonzero(is_start)
    seg_lens = np.diff(np.append(seg_starts, n))

    keep_seg = seg_lens >= 2
    if not keep_seg.all():
        q = q[np.repeat(keep_seg, seg_lens)]
        seg_lens = seg_lens[keep_seg]
        seg_starts = np.cumsum(seg_lens) - seg_lens
        if len(seg_lens) == 0:
            return None
        is_start = np.zeros(len(q), dtype=bool)
        is_start[seg_starts] = True

    deltas = np.diff(q, axis=0)
    inner = ~is_start[1:]
    dx = deltas[inner, 0].astype("<i2")
    dy = deltas[inner, 1].astype("<i2")

    return b"".join((
        struct.pack("<I", len(seg_lens)),
        seg_lens.astype("<u4").tobytes(),
        q[seg_starts, 0].astype("<i4").tobytes(),
        q[seg_starts, 1].astype("<i4").tobytes(),
        dx.tobytes(),
        dy.tobytes(),
    ))


def _level_style(level, contours_config):
    name = str(level)
    unit = None
    for c_def in contours_config:
        if c_def.get("dynamic") and c_def.get("unit") in {"dam", "mb", "hPa"}:
            unit = c_def.get("unit")
            name = str(int(level)) if float(level).is_integer() else str(level)
            break

    match = next(
        (c for c in contours_config if c.get("dynamic") or c.get("target") == level),
        {},
    )
    return {
        "name": name,
        "unit": unit or match.get("unit", ""),
        "color": match.get("color", "#000000"),
        "width": match.get("width", 1.6),
        "opacity": match.get("opacity", 0.9),
    }


@timed("contour_math")
def extract_contour_levels(raw_arr, contours_config=None, contour_settings=None):
    if not contours_config:
        return []

    try:
        contour_settings = contour_settings or {}
        coarsen_stride = max(1, int(contour_settings.get("coarsen_stride", 2)))
        blur_kernel = tuple(contour_settings.get("blur_kernel", (5, 5)))
        blur_sigma = float(contour_settings.get("blur_sigma", 1.2))

        working_arr = np.nan_to_num(raw_arr, nan=0.0).astype(np.float32)
        if coarsen_stride > 1:
            working_arr = cv2.resize(
                working_arr,
                (max(1, working_arr.shape[1] // coarsen_stride), max(1, working_arr.shape[0] // coarsen_stride)),
                interpolation=cv2.INTER_AREA,
            )

        frame_h, frame_w = working_arr.shape
        smoothed = cv2.GaussianBlur(working_arr, blur_kernel, blur_sigma)
        smoothed_flipped = np.flipud(smoothed)
        smoothed_cyclic = np.hstack([smoothed_flipped, smoothed_flipped[:, :1]])

        lon_step = 360.0 / frame_w
        lons = np.linspace(-180.0, 180.0 + lon_step, frame_w + 1)
        lats = np.linspace(-90.0, 90.0, frame_h)
        cont_gen = contourpy.contour_generator(
            x=lons, y=lats, z=smoothed_cyclic,
            line_type=contourpy.LineType.ChunkCombinedOffset,
        )

        interval = 6.0
        explicit_levels = []

        for c_def in contours_config:
            if c_def.get("dynamic"):
                interval = float(c_def.get("interval", 6.0))
                valid_mask = np.isfinite(working_arr) & (working_arr > 0)
                if not np.any(valid_mask):
                    explicit_levels = []
                    break

                valid_values = working_arr[valid_mask]
                data_min = float(np.nanmin(valid_values))
                data_max = float(np.nanmax(valid_values))
                if np.isfinite(data_min) and np.isfinite(data_max) and data_max > data_min:
                    if "start" in c_def:
                        min_start = float(c_def["start"])
                        if data_max >= min_start:
                            end = math.floor(data_max / interval) * interval + (interval * 0.5)
                            explicit_levels = [float(v) for v in np.arange(min_start, end, interval) if v <= data_max]
                    else:
                        start = math.ceil(data_min / interval) * interval
                        end = math.floor(data_max / interval) * interval
                        explicit_levels = [float(v) for v in np.arange(start, end + (interval * 0.5), interval)]
                break
            if "target" in c_def:
                explicit_levels.append(float(c_def["target"]))

        if not explicit_levels:
            return []

        levels = []
        for target_val in sorted(set(explicit_levels)):
            payload = _pack_level(cont_gen, target_val)
            if payload is not None:
                levels.append({"props": _level_style(target_val, contours_config), "payload": payload})
        return levels
    except Exception as e:
        print(f"  ❌ Contour extraction exception: {e}", flush=True)
        return []


@timed("pack")
def pack_step(levels):
    return {
        "blob": b"".join(l["payload"] for l in levels),
        "props": [l["props"] for l in levels],
    }


def assemble_contour_file(steps):
    parts = [CONTOUR_FORMAT.encode("ascii"), struct.pack("<I", len(steps))]
    for step in sorted(steps):
        entry = steps[step]
        parts.append(struct.pack("<III", int(step), len(entry["props"]), len(entry["blob"])))
        parts.append(entry["blob"])
    return b"".join(parts)


# ---------------------------------------------------------------------------
# Normalizer & HF ERA5 Valid-Time Climatology
# ---------------------------------------------------------------------------

def normalize_array(raw_arr, param_config):
    scaling = param_config.get("scaling", {})
    mode = scaling.get("mode", "linear")

    if mode == "piecewise" and "val_points" in scaling and "byte_points" in scaling:
        multiplier = scaling.get("unit_multiplier", 1.0)
        v = np.nan_to_num(raw_arr, nan=0.0) * multiplier
        return np.interp(v, scaling["val_points"], scaling["byte_points"]).astype(np.uint8)
    else:
        min_v = scaling.get("min_val", param_config.get("min_val", 0.0))
        max_v = scaling.get("max_val", param_config.get("max_val", 255.0))
        multiplier = scaling.get("unit_multiplier", 1.0)

        arr = np.array(raw_arr, dtype=np.float32, copy=True)
        if multiplier != 1.0:
            arr *= multiplier
        np.nan_to_num(arr, copy=False, nan=min_v)
        np.clip(arr, min_v, max_v, out=arr)
        arr -= min_v
        arr /= (max_v - min_v)
        arr *= 255.0
        return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def _load_clim_month_npz(clim_key, month):
    cache_key = f"npz_{clim_key}_{month:02d}"
    with _CLIM_LOCK:
        if cache_key in CLIMATOLOGY_CACHE:
            return CLIMATOLOGY_CACHE[cache_key]

        os.makedirs(CLIM_CACHE_DIR, exist_ok=True)
        fname = f"era5_{clim_key}_clim_{month:02d}.npz"
        local_path = os.path.join(CLIM_CACHE_DIR, fname)

        if not os.path.exists(local_path):
            from huggingface_hub import hf_hub_download
            local_path = hf_hub_download(
                repo_id=CLIM_HF_REPO,
                filename=fname,
                repo_type="dataset",
                local_dir=CLIM_CACHE_DIR,
            )

        with np.load(local_path) as zf:
            arr_data = zf["data"].astype(np.float32)
            if arr_data.ndim == 4 and arr_data.shape[0] <= 8 and arr_data.shape[1] >= 28:
                arr_data = np.transpose(arr_data, (1, 0, 2, 3))
            entry = {
                "data": arr_data,
                "doys": zf["doys"].astype(np.int32),
                "hours": zf["hours"].astype(np.int32),
            }
        CLIMATOLOGY_CACHE[cache_key] = entry
        print(f"  📖 Loaded HF climatology: {fname}", flush=True)
        return entry


def _sample_clim_at_dt(clim_key, dt_utc, target_shape=(1201, 2400)):
    leap_doy = datetime.date(2020, dt_utc.month, dt_utc.day).timetuple().tm_yday
    entry = _load_clim_month_npz(clim_key, dt_utc.month)
    data = entry["data"]
    doys = entry["doys"]
    hours = entry["hours"]

    d_matches = np.where(doys == leap_doy)[0]
    d_idx = int(d_matches[0]) if len(d_matches) > 0 else 0

    if data.ndim == 3:
        grid = data[d_idx]
    elif data.ndim == 4 and len(hours) <= 1:
        grid = data[d_idx, (dt_utc.hour // 6) % data.shape[1]]
    else:
        hr = dt_utc.hour
        h_idx = int(np.argmin(np.abs(hours - hr)))
        if hours[h_idx] == hr:
            grid = data[d_idx, h_idx]
        else:
            h0 = (hr // 6) * 6
            h1_dt = dt_utc + datetime.timedelta(hours=(h0 + 6 - hr))
            h0_idx = int(np.where(hours == h0)[0][0])
            g0 = data[d_idx, h0_idx]

            next_doy = datetime.date(2020, h1_dt.month, h1_dt.day).timetuple().tm_yday
            next_entry = _load_clim_month_npz(clim_key, h1_dt.month)
            nd_matches = np.where(next_entry["doys"] == next_doy)[0]
            nd_idx = int(nd_matches[0]) if len(nd_matches) > 0 else 0
            h1_idx = int(np.where(next_entry["hours"] == h1_dt.hour)[0][0])
            g1 = next_entry["data"][nd_idx, h1_idx]

            w = (hr - h0) / 6.0
            grid = (1.0 - w) * g0 + w * g1

    if grid.shape != target_shape:
        grid = cv2.resize(grid, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_LINEAR)
    return grid.astype(np.float32)


def get_climatology_grid(clim_key, target_date=None, chosen_run=0, step=0, target_shape=(1201, 2400)):
    if target_date and len(str(target_date)) >= 8:
        td = str(target_date)
        init_dt = datetime.datetime(int(td[:4]), int(td[4:6]), int(td[6:8]), int(chosen_run), 0, tzinfo=datetime.timezone.utc)
    else:
        init_dt = datetime.datetime.now(datetime.timezone.utc).replace(minute=0, second=0, microsecond=0)

    valid_dt = init_dt + datetime.timedelta(hours=int(step))
    return _sample_clim_at_dt(clim_key, valid_dt, target_shape=target_shape)


# ---------------------------------------------------------------------------
# ECCC MSC Datamart Discovery + Per-Hour Deduplicated GRIB2 Fetch
# ---------------------------------------------------------------------------

def _step_dir_urls(target_date, chosen_run, step):
    hh = str(chosen_run).zfill(2)
    hhh = f"{int(step):03d}"
    return [
        f"https://dd.weather.gc.ca/{target_date}/WXO-DD/model_gdps/15km/{hh}/{hhh}/",
        f"https://dd.weather.gc.ca/today/model_gdps/15km/{hh}/{hhh}/",
    ]


def list_datamart_step_tokens(target_date, chosen_run, step):
    """
    Lists available GDPS GRIB2 tokens in a single forecast-hour directory.
    Returns (base_dir_url, set_of_tokens). Zero 404 storms when polling live runs.
    """
    hh = str(chosen_run).zfill(2)
    hhh = f"{int(step):03d}"
    prefix = f"{target_date}T{hh}Z_MSC_GDPS_"
    suffix = f"_LatLon0.15_PT{hhh}H.grib2"
    pattern = re.compile(re.escape(prefix) + r'([^"<>]+?)' + re.escape(suffix))

    sess = _get_session()
    for base_url in _step_dir_urls(target_date, chosen_run, step):
        try:
            r = sess.get(base_url, timeout=15)
            if r.status_code != 200:
                continue
            tokens = set(pattern.findall(r.text))
            if tokens:
                return base_url, tokens
        except Exception:
            continue
    return None, set()


def _canonicalize_gdps_units(arr, token, unit_attr):
    """Guards against any GRIB2 unit variation using both token semantics and cfgrib attrs."""
    u = (unit_attr or "").strip().lower()
    if token in ("Precip-Accum_Sfc", "Snow-Accum_Sfc", "FreezingRain-Accum_Sfc"):
        if u in ("m", "m of water equivalent"):
            arr = arr * 1000.0
    elif token == "PrecipRate_Sfc":
        if u in ("m s**-1", "m/s"):
            arr = arr * 1000.0
    elif token == "SnowDepth_Sfc":
        if u == "cm":
            arr = arr / 100.0
        elif u == "mm":
            arr = arr / 1000.0
    elif token == "TotalCloudCover_Sfc":
        if np.isfinite(arr).any() and float(np.nanmax(arr)) <= 1.5:
            arr = arr * 100.0
    elif token.startswith("AirTemp_") or token.startswith("DewPoint_"):
        if ("c" in u and "k" not in u) or (np.isfinite(arr).any() and float(np.nanmax(arr)) < 150.0):
            arr = arr + 273.15
    elif token in ("Pressure_MSL", "Pressure_Sfc"):
        if u in ("hpa", "mb") or (np.isfinite(arr).any() and float(np.nanmax(arr)) < 2000.0):
            arr = arr * 100.0
    elif token.startswith("GeopotentialHeight_") or token.startswith("Thickness_"):
        if "m**2" in u or "m2" in u:
            arr = arr / diag.GRAVITY
    elif token == "PrecipType-Instant_Sfc":
        arr = np.where((arr >= 0) & (arr <= 20), arr, 0.0)
    return arr.astype(np.float32, copy=False)


def fetch_and_decode_gdps_token(base_dir_url, target_date, chosen_run, step, token, tmp_dir):
    """Downloads one single-message GDPS 15km GRIB2 file and decodes it to sorted float32 (N->S, -180..180)."""
    hh = str(chosen_run).zfill(2)
    hhh = f"{int(step):03d}"
    fname = f"{target_date}T{hh}Z_MSC_GDPS_{token}_LatLon0.15_PT{hhh}H.grib2"
    url = f"{base_dir_url}{fname}"
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", token)
    tmp_path = os.path.join(tmp_dir, f"gdps_{step:03d}_{safe}_{threading.get_ident()}.grib2")

    sess = _get_session()
    try:
        with tm("download"):
            r = None
            for attempt in range(3):
                try:
                    r = sess.get(url, timeout=45)
                    if r.status_code == 200:
                        break
                    if r.status_code == 404:
                        return None, None, None
                except Exception:
                    pass
                time.sleep(0.6 * (attempt + 1))
            if r is None or r.status_code != 200 or not r.content:
                return None, None, None
            with open(tmp_path, "wb") as f:
                f.write(r.content)

        with tm("decode"):
            with xr.open_dataset(
                tmp_path,
                engine="cfgrib",
                backend_kwargs={"errors": "ignore", "indexpath": ""},
            ) as ds:
                if "lon" in ds.coords:
                    ds = ds.rename({"lon": "longitude"})
                if "lat" in ds.coords:
                    ds = ds.rename({"lat": "latitude"})
                ds = ds.sortby("latitude", ascending=False)
                if ds.longitude.max() > 180:
                    ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby("longitude")

                vname = list(ds.data_vars)[0]
                da = ds[vname]
                unit_attr = da.attrs.get("units", "")
                arr = np.squeeze(da.values).astype(np.float32)
                lats = ds.latitude.values.astype(np.float32)
                lons = ds.longitude.values.astype(np.float32)

        arr = _canonicalize_gdps_units(arr, token, unit_attr)
        return arr, lats, lons
    except Exception as e:
        print(f"  ⚠️ Decode error F{step:03d} ({token}): {e}", flush=True)
        return None, None, None
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Per-Parameter Token Requirement Introspection
# ---------------------------------------------------------------------------

def tokens_needed_for_param(param_config, step):
    toks = set()

    t = param_config.get("gdps_token")
    if isinstance(t, list):
        toks.update(t)
    elif isinstance(t, str):
        toks.add(t)

    if param_config.get("ptype_source"):
        toks.add(param_config["ptype_source"]["gdps_token"])
    for cs in param_config.get("contour_sources", []):
        toks.add(cs["gdps_token"])
    if param_config.get("contour_source"):
        toks.add(param_config["contour_source"]["gdps_token"])

    d = param_config.get("derived")
    lvls = param_config.get("levelist", [])
    if d == "feels_like":
        toks.update(["AirTemp_AGL-2m", "DewPoint_AGL-2m", "WindU_AGL-10m", "WindV_AGL-10m"])
    elif d in ("pwat", "pwat_anom"):
        toks.update(["Pressure_Sfc", "SpecificHumidity_AGL-2m"])
        for l in lvls:
            toks.add(isbl("SpecificHumidity", l))
    elif d == "kuchera_snow":
        for l in lvls:
            toks.add(isbl("AirTemp", l))
    elif d == "lr700_500_anom":
        for l in lvls:
            toks.add(isbl("AirTemp", l))
            toks.add(isbl("GeopotentialHeight", l))
    elif d in ("moisture_transport", "ivt"):
        for l in lvls:
            toks.add(isbl("SpecificHumidity", l))
            toks.add(isbl("WindU", l))
            toks.add(isbl("WindV", l))
    elif d in ("q_vector", "q_div_layer"):
        for l in lvls:
            toks.add(isbl("AirTemp", l))
            toks.add(isbl("GeopotentialHeight", l))
    elif d in ("temp_adv_fronto", "sepv_layer", "theta_2pvu"):
        for l in lvls:
            toks.add(isbl("AirTemp", l))
            toks.add(isbl("WindU", l))
            toks.add(isbl("WindV", l))

    return toks


def is_sequential_param(param_config):
    pid = param_config["id"].lower()
    if param_config.get("interval_hours"):
        return True
    if param_config.get("is_max_accum"):
        return True
    if param_config.get("derived") in ("kuchera_snow", "snow_depth"):
        return True
    if pid in ("asnow", "fzra", "tp"):
        return True
    return False


# ---------------------------------------------------------------------------
# Per-Step Computation Using Deduplicated Hour Cache
# ---------------------------------------------------------------------------

def compute_param_for_step(param_config, step, cache, lats, lons, target_date, chosen_run, f000_missing_ok=False):
    pid = param_config["id"].lower()
    derived = param_config.get("derived")
    lvls = param_config.get("levelist", [])
    seq = is_sequential_param(param_config)

    if step == 0 and f000_missing_ok:
        req = tokens_needed_for_param(param_config, 0)
        if not req.issubset(cache.keys()):
            if pid in ZERO_AT_F000_PARAMS:
                shape = (len(lats), len(lons))
                zeros = np.zeros(shape, dtype=np.float32)
                if derived == "kuchera_snow":
                    t_lvls = [isbl("AirTemp", l) for l in lvls]
                    if all(tk in cache for tk in t_lvls):
                        slr = diag.compute_kuchera_slr({int(l): cache[isbl("AirTemp", l)] for l in lvls})
                    else:
                        slr = np.full(shape, 10.0, dtype=np.float32)
                    return "ok", {"swe_in": zeros, "slr": slr}, pack_step([]), None
                return "ok", zeros, pack_step([]), None
            if pid in SKIP_IF_MISSING_F000_PARAMS:
                return "skip", None, None, None

    if derived == "kuchera_snow":
        tok = param_config["gdps_token"]
        t_toks = [isbl("AirTemp", l) for l in lvls]
        if tok not in cache or any(tk not in cache for tk in t_toks):
            return "missing", None, None, None
        slr = diag.compute_kuchera_slr({int(l): cache[isbl("AirTemp", l)] for l in lvls})
        swe_in = np.maximum(0.0, np.nan_to_num(cache[tok], nan=0.0)) * 0.0393701
        return "ok", {"swe_in": swe_in.astype(np.float32), "slr": slr}, pack_step([]), None

    if derived == "snow_depth":
        tok = param_config["gdps_token"]
        if tok not in cache:
            return "missing", None, None, None
        depth_in = (np.maximum(0.0, np.nan_to_num(cache[tok], nan=0.0)) * 39.3701).astype(np.float32)
        return "ok", depth_in, pack_step([]), None

    if derived == "feels_like":
        req = ["AirTemp_AGL-2m", "DewPoint_AGL-2m", "WindU_AGL-10m", "WindV_AGL-10m"]
        if any(tk not in cache for tk in req):
            return "missing", None, None, None
        app_k = diag.compute_apparent_temperature_k(
            cache["AirTemp_AGL-2m"], cache["DewPoint_AGL-2m"],
            cache["WindU_AGL-10m"], cache["WindV_AGL-10m"],
        )
        return "ok", normalize_array(app_k, param_config), pack_step([]), None

    if derived in ("pwat", "pwat_anom"):
        q_toks = [isbl("SpecificHumidity", l) for l in lvls]
        if any(tk not in cache for tk in q_toks) or "Pressure_Sfc" not in cache:
            return "missing", None, None, None
        q_d = {int(l): cache[isbl("SpecificHumidity", l)] for l in lvls}
        q_sfc = cache.get("SpecificHumidity_AGL-2m")
        pwat_mm = diag.compute_pwat_mm(q_d, lvls, psfc_pa=cache["Pressure_Sfc"], q_sfc=q_sfc)
        if derived == "pwat_anom":
            clim = get_climatology_grid(param_config["clim_key"], target_date, chosen_run, step, pwat_mm.shape)
            anom_in = (pwat_mm - clim) * 0.0393701
            return "ok", normalize_array(anom_in, param_config), pack_step([]), None
        return "ok", normalize_array(pwat_mm, param_config), pack_step([]), None

    if derived == "lr700_500_anom":
        req = [isbl("AirTemp", 700), isbl("AirTemp", 500), isbl("GeopotentialHeight", 700), isbl("GeopotentialHeight", 500)]
        if any(tk not in cache for tk in req):
            return "missing", None, None, None
        t7, t5 = cache[isbl("AirTemp", 700)], cache[isbl("AirTemp", 500)]
        z7, z5 = cache[isbl("GeopotentialHeight", 700)], cache[isbl("GeopotentialHeight", 500)]
        dz_km = np.maximum(0.5, (z5 - z7) / 1000.0)
        lr = -(t5 - t7) / dz_km
        clim = get_climatology_grid(param_config["clim_key"], target_date, chosen_run, step, lr.shape)
        return "ok", normalize_array(lr - clim, param_config), pack_step([]), None

    if derived == "temp_adv_fronto":
        lvl = int(lvls[0])
        req = [isbl("AirTemp", lvl), isbl("WindU", lvl), isbl("WindV", lvl)]
        if any(tk not in cache for tk in req):
            return "missing", None, None, None
        adv, fronto = diag.compute_temp_advection_and_frontogenesis(
            cache[req[0]], cache[req[1]], cache[req[2]], lats, lons
        )
        c_levels = extract_contour_levels(
            fronto, param_config.get("contours", []), param_config.get("contours_settings")
        )
        return "ok", normalize_array(adv, param_config), pack_step(c_levels), None

    if derived == "q_vector":
        lvl = int(lvls[0])
        req = [isbl("AirTemp", lvl), isbl("GeopotentialHeight", lvl)]
        if any(tk not in cache for tk in req):
            return "missing", None, None, None
        q_mag, _ = diag.compute_q_vector(cache[req[0]], cache[req[1]] * diag.GRAVITY, lvl, lats, lons)
        return "ok", normalize_array(q_mag, param_config), pack_step([]), None

    if derived == "q_div_layer":
        for l in lvls:
            if isbl("AirTemp", l) not in cache or isbl("GeopotentialHeight", l) not in cache:
                return "missing", None, None, None
        divs = [
            diag.compute_q_vector(
                cache[isbl("AirTemp", l)], cache[isbl("GeopotentialHeight", l)] * diag.GRAVITY, int(l), lats, lons
            )[1]
            for l in lvls
        ]
        return "ok", normalize_array(np.mean(np.stack(divs, axis=0), axis=0), param_config), pack_step([]), None

    if derived in ("ivt", "moisture_transport"):
        for l in lvls:
            if isbl("SpecificHumidity", l) not in cache or isbl("WindU", l) not in cache or isbl("WindV", l) not in cache:
                return "missing", None, None, None
        q_d = {int(l): cache[isbl("SpecificHumidity", l)] for l in lvls}
        u_d = {int(l): cache[isbl("WindU", l)] for l in lvls}
        v_d = {int(l): cache[isbl("WindV", l)] for l in lvls}
        val = diag.compute_ivt_or_layer_transport(q_d, u_d, v_d, lvls, as_mean_gkg_ms=False)
        return "ok", normalize_array(val, param_config), pack_step([]), None

    if derived == "sepv_layer":
        p_bot, p_top = max(lvls), min(lvls)
        req = [
            isbl("AirTemp", p_bot), isbl("WindU", p_bot), isbl("WindV", p_bot),
            isbl("AirTemp", p_top), isbl("WindU", p_top), isbl("WindV", p_top),
        ]
        if any(tk not in cache for tk in req):
            return "missing", None, None, None
        sepv = diag.compute_layer_sepv(
            cache[req[0]], cache[req[1]], cache[req[2]], p_bot,
            cache[req[3]], cache[req[4]], cache[req[5]], p_top,
            lats, lons,
        )
        return "ok", normalize_array(sepv, param_config), pack_step([]), None

    if derived == "theta_2pvu":
        for l in lvls:
            if isbl("AirTemp", l) not in cache or isbl("WindU", l) not in cache or isbl("WindV", l) not in cache:
                return "missing", None, None, None
        t_d = {int(l): cache[isbl("AirTemp", l)] for l in lvls}
        u_d = {int(l): cache[isbl("WindU", l)] for l in lvls}
        v_d = {int(l): cache[isbl("WindV", l)] for l in lvls}
        th = diag.compute_2pvu_theta(t_d, u_d, v_d, lvls, lats, lons, target_pvu=2.0)
        return "ok", normalize_array(th, param_config), pack_step([]), None

    tok = param_config.get("gdps_token")
    if isinstance(tok, list):
        if any(tk not in cache for tk in tok):
            return "missing", None, None, None
        raw = np.mean(np.stack([cache[tk] for tk in tok], axis=0), axis=0).astype(np.float32)
    else:
        if tok not in cache:
            return "missing", None, None, None
        raw = cache[tok].copy()

    contour_sources = param_config.get("contour_sources")
    if not contour_sources and param_config.get("contour_source"):
        contour_sources = [param_config["contour_source"]]
    if contour_sources:
        for cs in contour_sources:
            if cs["gdps_token"] not in cache:
                return "missing", None, None, None

    ptype_arr = None
    ptype_src = param_config.get("ptype_source")
    if ptype_src:
        pt_tok = ptype_src["gdps_token"]
        if pt_tok in cache:
            ptype_arr = np.clip(np.rint(np.nan_to_num(cache[pt_tok], nan=0.0)), 0, 255).astype(np.uint8)
        elif step > 0:
            return "missing", None, None, None

    if seq:
        return "ok", np.nan_to_num(raw, nan=0.0).astype(np.float32), pack_step([]), ptype_arr

    if param_config.get("is_anomaly") or pid.endswith("_anom"):
        clim_key = param_config.get("clim_key")
        anom_kind = param_config.get("anom_kind", "height")
        if clim_key:
            clim = get_climatology_grid(clim_key, target_date, chosen_run, step, raw.shape)
            if anom_kind == "height":
                raw = raw - clim
            elif anom_kind == "mslp":
                raw = (raw / 100.0) - clim
            elif anom_kind == "wind":
                raw = (raw - clim) * 1.943844
            else:
                raw = raw - clim
    elif param_config.get("unit") == "dam":
        raw = raw / 10.0
    elif param_config.get("unit") in {"mb", "hPa"}:
        raw = raw / 100.0

    contour_levels = []
    if contour_sources:
        for cs in contour_sources:
            c_raw = cache[cs["gdps_token"]].copy()
            c_unit = cs.get("unit")
            if c_unit == "dam":
                c_raw = c_raw / 10.0
            elif c_unit in {"mb", "hPa"}:
                c_raw = c_raw / 100.0
            c_defs = cs.get("contours", param_config.get("contours", []))
            c_sets = cs.get("contours_settings", param_config.get("contours_settings"))
            contour_levels.extend(extract_contour_levels(c_raw, c_defs, c_sets))
    elif param_config.get("contours"):
        contour_levels.extend(
            extract_contour_levels(raw, param_config["contours"], param_config.get("contours_settings"))
        )

    return "ok", normalize_array(raw, param_config), pack_step(contour_levels), ptype_arr


# ---------------------------------------------------------------------------
# Per-Parameter Live State (Out-of-Order Safe + Chronological Frontier)
# ---------------------------------------------------------------------------

class LiveParamState:
    def __init__(self, param_config, target_date, chosen_run, work_dir):
        self.cfg = param_config
        self.pid = param_config["id"]
        self.target_date = target_date
        self.chosen_run = chosen_run
        self.seq = is_sequential_param(param_config)
        self.derived = param_config.get("derived")
        self.interval_h = param_config.get("interval_hours")
        self.is_max_accum = bool(param_config.get("is_max_accum"))
        self.is_precip_anom = param_config.get("anom_kind") == "precip_window"
        self.clim_key = param_config.get("clim_key")

        self.work_dir = os.path.join(work_dir, f"state_{self.pid}")
        os.makedirs(self.work_dir, exist_ok=True)

        self.raw_files = {}
        self.ready_frames = {}
        self.ready_ptype = {}
        self.contour_steps = {}
        self.skipped_steps = set()

        self.frontier_idx = 0
        self.prev_raw = None
        self.running_arr = None
        self.base0_arr = None
        self.cum_history = {}
        self.sealed_chunks = set()
        self.published_chunks = []
        self.frame_w = 0
        self.frame_h = 0

    def record_step_result(self, step, status, payload, packed_contours, ptype_arr):
        if status == "skip":
            self.skipped_steps.add(step)
            return
        if status != "ok" or payload is None:
            return

        if packed_contours and packed_contours.get("props"):
            self.contour_steps[step] = packed_contours
        if ptype_arr is not None:
            self.ready_ptype[step] = ptype_arr

        if not self.seq:
            self.frame_h, self.frame_w = payload.shape
            self.ready_frames[step] = payload
        else:
            if isinstance(payload, dict):
                self.frame_h, self.frame_w = payload["swe_in"].shape
                fpath = os.path.join(self.work_dir, f"raw_{step:03d}.npz")
                np.savez(fpath, **payload)
            else:
                self.frame_h, self.frame_w = payload.shape
                fpath = os.path.join(self.work_dir, f"raw_{step:03d}.npy")
                np.save(fpath, payload)
            self.raw_files[step] = fpath

    def mark_step_skipped(self, step):
        self.skipped_steps.add(step)

    def _save_cum(self, step, arr):
        p = os.path.join(self.work_dir, f"cum_{step:03d}.npy")
        np.save(p, arr.astype(np.float32))
        self.cum_history[step] = p

    def _load_cum(self, step):
        return np.load(self.cum_history[step])

    def _prune_cum_before(self, keep_min_step):
        for st in [k for k in self.cum_history if k < keep_min_step]:
            p = self.cum_history.pop(st)
            if os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass

    def advance_frontier(self):
        if not self.seq:
            return

        while self.frontier_idx < len(FORECAST_STEPS):
            s = FORECAST_STEPS[self.frontier_idx]
            if s in self.skipped_steps:
                self.frontier_idx += 1
                continue
            if s not in self.raw_files:
                break

            raw_path = self.raw_files.pop(s)
            try:
                raw_obj = dict(np.load(raw_path)) if raw_path.endswith(".npz") else np.load(raw_path)
            finally:
                if os.path.exists(raw_path):
                    try:
                        os.remove(raw_path)
                    except Exception:
                        pass

            if self.derived == "kuchera_snow":
                cur_swe = raw_obj["swe_in"]
                cur_slr = raw_obj["slr"]
                if self.prev_raw is None:
                    self.running_arr = np.zeros_like(cur_swe, dtype=np.float32)
                else:
                    inc = np.maximum(0.0, cur_swe - self.prev_raw) * cur_slr
                    self.running_arr = self.running_arr + inc
                self.prev_raw = cur_swe

                if self.interval_h:
                    self._save_cum(s, self.running_arr)
                    cands = [st for st in self.cum_history if st <= s - self.interval_h]
                    if cands:
                        anchor = max(cands)
                        diff = np.maximum(0.0, self.running_arr - self._load_cum(anchor))
                        self._prune_cum_before(anchor)
                    else:
                        diff = self.running_arr
                    self.ready_frames[s] = normalize_array(diff, self.cfg)
                else:
                    self.ready_frames[s] = normalize_array(self.running_arr, self.cfg)

            elif self.derived == "snow_depth":
                cur = raw_obj
                if self.base0_arr is None:
                    self.base0_arr = cur.copy()
                if self.interval_h:
                    self._save_cum(s, cur)
                    cands = [st for st in self.cum_history if st <= s - self.interval_h]
                    if cands:
                        anchor = max(cands)
                        base = self._load_cum(anchor)
                        self._prune_cum_before(anchor)
                    else:
                        base = self.base0_arr
                    self.ready_frames[s] = normalize_array(np.maximum(0.0, cur - base), self.cfg)
                else:
                    self.ready_frames[s] = normalize_array(np.maximum(0.0, cur - self.base0_arr), self.cfg)

            elif self.is_max_accum:
                cur = raw_obj
                if self.running_arr is None:
                    self.running_arr = cur.copy()
                else:
                    self.running_arr = np.maximum(self.running_arr, cur)
                self.ready_frames[s] = normalize_array(self.running_arr, self.cfg)

            else:
                cur = np.maximum(0.0, raw_obj)
                if self.interval_h:
                    self._save_cum(s, cur)
                    target_prev = s - self.interval_h
                    if target_prev <= 0:
                        prev_arr = self._load_cum(0) if 0 in self.cum_history else 0.0
                        actual_span_h = max(1, s)
                    else:
                        cands = [st for st in self.cum_history if st <= target_prev]
                        if cands:
                            anchor = max(cands)
                            prev_arr = self._load_cum(anchor)
                            actual_span_h = max(1, s - anchor)
                            self._prune_cum_before(anchor)
                        else:
                            prev_arr = 0.0
                            actual_span_h = max(1, s)

                    diff_mm = np.maximum(0.0, cur - prev_arr)
                    if self.is_precip_anom and self.clim_key:
                        clim_mm = get_climatology_grid(
                            self.clim_key, self.target_date, self.chosen_run, s, diff_mm.shape
                        )
                        if actual_span_h < self.interval_h:
                            clim_mm = clim_mm * (actual_span_h / float(self.interval_h))
                        anom_in = (diff_mm - clim_mm) * 0.0393701
                        self.ready_frames[s] = normalize_array(anom_in, self.cfg)
                    else:
                        self.ready_frames[s] = normalize_array(diff_mm, self.cfg)
                else:
                    self.ready_frames[s] = normalize_array(cur, self.cfg)

            self.frontier_idx += 1

    def is_chunk_ready(self, chunk_idx):
        if chunk_idx in self.sealed_chunks:
            return False
        for step in CHUNK_DEFINITIONS[chunk_idx]:
            if step not in self.ready_frames and step not in self.skipped_steps:
                return False
        return True

    def write_chunk_assets(self, chunk_idx, staging_dir, gz_pool, gz_futures):
        chunk_steps_all = CHUNK_DEFINITIONS[chunk_idx]
        steps_present = [s for s in chunk_steps_all if s in self.ready_frames]
        self.sealed_chunks.add(chunk_idx)

        if not steps_present:
            return False

        patterns = self.cfg["filename_patterns"]
        frames = [self.ready_frames.pop(s) for s in steps_present]
        ptypes = [self.ready_ptype.pop(s, None) for s in steps_present]

        vol_arr = np.stack(frames, axis=0).astype(np.uint8)
        vol_fname = patterns["volume"].format(
            model=MODEL_NAME,
            param=self.pid,
            date=self.target_date,
            run=self.chosen_run,
            chunk_idx=chunk_idx,
        )
        gz_futures.append(gz_pool.submit(_gzip_to_file, os.path.join(staging_dir, vol_fname), vol_arr.tobytes()))

        chunk_manifest = {
            "file": vol_fname,
            "forecast_steps": steps_present,
            "frame_count": len(steps_present),
        }
        if any(p is not None for p in ptypes) and all(p is not None for p in ptypes):
            pt_fname = vol_fname.replace("_volume_", "_ptype_volume_")
            pt_arr = np.stack(ptypes, axis=0).astype(np.uint8)
            gz_futures.append(gz_pool.submit(_gzip_to_file, os.path.join(staging_dir, pt_fname), pt_arr.tobytes()))
            chunk_manifest["ptype_file"] = pt_fname

        self.published_chunks.append(chunk_manifest)

        if self.contour_steps and "run_contours" in patterns:
            contour_binary = assemble_contour_file(self.contour_steps)
            compressed_contours = gzip.compress(contour_binary, compresslevel=6)
            if len(compressed_contours) >= 100:
                run_contour_fname = patterns["run_contours"].format(
                    model=MODEL_NAME, param=self.pid, date=self.target_date, run=self.chosen_run.lower()
                )
                versioned_bin_fname = run_contour_fname.replace(".json", f"_c{chunk_idx}.bin.gz")
                master_contours = {
                    "model": MODEL_NAME,
                    "parameter": self.pid,
                    "run": f"{self.chosen_run}z",
                    "date": self.target_date,
                    "steps": {
                        str(st): {
                            "type": "FeatureCollection",
                            "features": [
                                {
                                    "type": "Feature",
                                    "geometry": {"type": "MultiLineString", "coordinates": []},
                                    "properties": props,
                                }
                                for props in self.contour_steps[st]["props"]
                            ],
                        }
                        for st in sorted(self.contour_steps)
                    },
                    "binary": {
                        "format": CONTOUR_FORMAT,
                        "scale": CONTOUR_COORD_SCALE,
                        "file": versioned_bin_fname,
                    },
                }
                with open(os.path.join(staging_dir, versioned_bin_fname), "wb") as f:
                    f.write(compressed_contours)
                with open(os.path.join(staging_dir, run_contour_fname), "w") as f:
                    json.dump(master_contours, f, separators=(",", ":"))
                if "latest_contours" in patterns:
                    latest_c_fname = patterns["latest_contours"].format(model=MODEL_NAME, param=self.pid)
                    with open(os.path.join(staging_dir, latest_c_fname), "w") as f:
                        json.dump(master_contours, f, separators=(",", ":"))

        total_frames = sum(c["frame_count"] for c in self.published_chunks)
        init_iso = f"{self.target_date[:4]}-{self.target_date[4:6]}-{self.target_date[6:]}T{self.chosen_run}:00:00Z"
        manifest = {
            "model": MODEL_NAME,
            "parameter": self.pid,
            "name": self.cfg.get("name", self.pid),
            "unit": self.cfg.get("unit", ""),
            "scaling": self.cfg.get("scaling", {}),
            "run": f"{self.chosen_run}z",
            "date": self.target_date,
            "init_time": init_iso,
            "type": "volume_chunked",
            "total_frames": total_frames,
            "frame_width": self.frame_w,
            "frame_height": self.frame_h,
            "temp_min_k": self.cfg.get("min_val", self.cfg.get("scaling", {}).get("min_val", 0.0)),
            "temp_max_k": self.cfg.get("max_val", self.cfg.get("scaling", {}).get("max_val", 255.0)),
            "chunks": self.published_chunks,
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat() + "Z",
        }

        run_m_fname = patterns["run_manifest"].format(
            model=MODEL_NAME, param=self.pid, date=self.target_date, run=self.chosen_run.lower()
        )
        m_files = [run_m_fname]
        if "latest_manifest" in patterns:
            m_files.append(patterns["latest_manifest"].format(model=MODEL_NAME, param=self.pid))
        for mf in m_files:
            with open(os.path.join(staging_dir, mf), "w") as f:
                json.dump(manifest, f, indent=2)

        return True

    def cleanup(self):
        shutil.rmtree(self.work_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Hugging Face Atomic Chunk Commit (with stagger + retry) & Pruning
# ---------------------------------------------------------------------------

def upload_chunk_commit_to_hf(staging_dir, commit_msg, batch_index=0):
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print(f"  ⚠️ HF_TOKEN not set; skipping upload ({commit_msg})", flush=True)
        return

    all_files = [
        fname for fname in os.listdir(staging_dir)
        if os.path.isfile(os.path.join(staging_dir, fname))
    ]
    if not all_files:
        return

    asset_tuples = [(os.path.join(staging_dir, f), f) for f in all_files if not f.endswith(".json")]
    json_tuples = [(os.path.join(staging_dir, f), f) for f in all_files if f.endswith(".json")]

    from huggingface_hub import batch_bucket_files

    max_attempts = 8
    for attempt in range(1, max_attempts + 1):
        try:
            if asset_tuples:
                batch_bucket_files(bucket_id=HF_DATASET_REPO, add=asset_tuples, token=hf_token)
            if json_tuples:
                batch_bucket_files(bucket_id=HF_DATASET_REPO, add=json_tuples, token=hf_token)
            print(f"  ✅ HF bucket upload pushed: {commit_msg}", flush=True)
            return
        except Exception as e:
            if attempt == max_attempts:
                print(f"  ❌ HF bucket upload failed after {max_attempts} attempts ({commit_msg}): {e}", flush=True)
                return
            backoff = min(60.0, (2.0 ** attempt) + random.uniform(1.0, 5.0))
            print(
                f"  ⚠️ HF bucket error (attempt {attempt}/{max_attempts}), retrying in {backoff:.1f}s: {e}",
                flush=True,
            )
            time.sleep(backoff)


def prune_old_huggingface_runs(repo_id=HF_DATASET_REPO, days_to_keep=3):
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        return

    cutoff_date = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days_to_keep)
    cutoff_int = int(cutoff_date.strftime("%Y%m%d"))
    print(f"\n🧹 Checking for GDPS HF bucket runs older than {cutoff_date.strftime('%Y-%m-%d')} (>{days_to_keep} days)...", flush=True)

    try:
        from huggingface_hub import list_bucket_tree, delete_bucket_files
        all_files = [
            item.path
            for item in list_bucket_tree(bucket_id=repo_id, token=hf_token)
            if getattr(item, "type", "file") == "file"
        ]
        files_to_delete = []
        for fname in all_files:
            match = re.search(r"_(\d{8})_", fname)
            if match and int(match.group(1)) < cutoff_int:
                files_to_delete.append(fname)

        if files_to_delete:
            print(f"  🗑️ Deleting {len(files_to_delete)} expired files...", flush=True)
            delete_bucket_files(bucket_id=repo_id, delete=files_to_delete, token=hf_token)
            print("  ✅ Pruning complete!", flush=True)
        else:
            print("  ✨ No expired files found.", flush=True)
    except Exception as e:
        print(f"  ⚠️ Could not prune old HF bucket files: {e}", flush=True)



# ---------------------------------------------------------------------------
# Live Hour-by-Hour Chunked Batch Orchestrator
# ---------------------------------------------------------------------------

def run_live_gdps_batch(param_keys, target_date, chosen_run, batch_name="batch", batch_index=0):
    all_configs = load_all_parameter_configs()
    valid_keys = [k for k in param_keys if k in all_configs]
    if not valid_keys:
        print("❌ No valid GDPS parameters supplied.", flush=True)
        return

    work_dir = os.path.join("/tmp", f"gdps_live_{target_date}_{chosen_run}z_{re.sub(r'[^a-zA-Z0-9_]+', '_', batch_name)}")
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(work_dir, exist_ok=True)
    dl_tmp_dir = os.path.join(work_dir, "dl_tmp")
    os.makedirs(dl_tmp_dir, exist_ok=True)

    states = {
        pid: LiveParamState(all_configs[pid], target_date, chosen_run, work_dir)
        for pid in valid_keys
    }

    batch_tokens_non0 = set()
    for pid in valid_keys:
        batch_tokens_non0 |= tokens_needed_for_param(all_configs[pid], 3)

    print(
        f"🌍 [GDPS-AI {batch_name}] Run: {target_date} {chosen_run}z | "
        f"{len(valid_keys)} params | {len(batch_tokens_non0)} unique Datamart tokens/hr | "
        f"{len(FORECAST_STEPS)} steps ({len(CHUNK_DEFINITIONS)} chunks)",
        flush=True,
    )

    step_done = set()
    step_completed_params = {s: set() for s in FORECAST_STEPS}
    step_first_gap_seen = {}
    f003_seen = False

    next_chunk_to_seal = 0
    run_start = time.monotonic()
    last_progress_at = run_start
    any_step_processed = False
    poll_count = 0

    def _seal_ready_chunks(force_all=False):
        nonlocal next_chunk_to_seal
        while next_chunk_to_seal < len(CHUNK_DEFINITIONS):
            c_idx = next_chunk_to_seal
            if not force_all:
                if not all(st.is_chunk_ready(c_idx) for st in states.values()):
                    break
            else:
                for step in CHUNK_DEFINITIONS[c_idx]:
                    for st in states.values():
                        if step not in st.ready_frames and step not in st.raw_files:
                            st.mark_step_skipped(step)
                for st in states.values():
                    st.advance_frontier()

            c_steps = CHUNK_DEFINITIONS[c_idx]
            staging_dir = os.path.join(work_dir, f"stage_c{c_idx}")
            if os.path.exists(staging_dir):
                shutil.rmtree(staging_dir, ignore_errors=True)
            os.makedirs(staging_dir, exist_ok=True)

            t_c = time.perf_counter()
            written_count = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=GZIP_THREADS) as gz_pool:
                gz_futures = []
                for st in states.values():
                    if st.write_chunk_assets(c_idx, staging_dir, gz_pool, gz_futures):
                        written_count += 1
                for fut in gz_futures:
                    fut.result()

            if written_count > 0:
                msg = (
                    f"GDPS {target_date} {chosen_run}z [{batch_name}] "
                    f"chunk {c_idx} (F{c_steps[0]:03d}-F{c_steps[-1]:03d}, {written_count} params)"
                )
                print(
                    f"\n📦 [{batch_name}] Chunk {c_idx} (F{c_steps[0]:03d}-F{c_steps[-1]:03d}) "
                    f"packed in {time.perf_counter() - t_c:.1f}s -> pushing 1 HF commit...",
                    flush=True,
                )
                upload_chunk_commit_to_hf(staging_dir, msg, batch_index=batch_index)

            shutil.rmtree(staging_dir, ignore_errors=True)
            next_chunk_to_seal += 1

    try:
        while next_chunk_to_seal < len(CHUNK_DEFINITIONS):
            poll_count += 1
            pending_steps = [s for s in FORECAST_STEPS if s not in step_done]
            if not pending_steps:
                _seal_ready_chunks(force_all=True)
                break

            probe_steps = pending_steps[:16]
            listings = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as list_pool:
                fut_map = {
                    list_pool.submit(list_datamart_step_tokens, target_date, chosen_run, s): s
                    for s in probe_steps
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    s = fut_map[fut]
                    base_url, avail_toks = fut.result()
                    if base_url and avail_toks:
                        listings[s] = (base_url, avail_toks)

            if 3 in listings and len(listings[3][1]) >= 10:
                f003_seen = True

            highest_available = max(listings.keys()) if listings else -1
            made_progress = False

            for step in sorted(listings.keys()):
                base_url, avail_toks = listings[step]
                remaining_pids = [p for p in valid_keys if p not in step_completed_params[step]]
                if not remaining_pids:
                    step_done.add(step)
                    continue

                f000_missing_ok = (step == 0 and f003_seen and F000_ANCHOR_TOKENS.issubset(avail_toks))

                ready_pids = []
                needed_tokens = set()
                for pid in remaining_pids:
                    req = tokens_needed_for_param(all_configs[pid], step)
                    if req.issubset(avail_toks):
                        ready_pids.append(pid)
                        needed_tokens |= req
                    elif f000_missing_ok and (pid in ZERO_AT_F000_PARAMS or pid in SKIP_IF_MISSING_F000_PARAMS):
                        ready_pids.append(pid)
                        if all_configs[pid].get("derived") == "kuchera_snow":
                            for l in all_configs[pid].get("levelist", []):
                                tk = isbl("AirTemp", l)
                                if tk in avail_toks:
                                    needed_tokens.add(tk)
                        needed_tokens.add("AirTemp_AGL-2m")

                if not ready_pids:
                    continue

                t_step = time.perf_counter()
                hour_cache = {}
                lats = None
                lons = None

                with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_DOWNLOAD_WORKERS) as dl_pool:
                    dl_futs = {
                        dl_pool.submit(
                            fetch_and_decode_gdps_token, base_url, target_date, chosen_run, step, tok, dl_tmp_dir
                        ): tok
                        for tok in sorted(needed_tokens)
                    }
                    for fut in concurrent.futures.as_completed(dl_futs):
                        tok = dl_futs[fut]
                        arr, la, lo = fut.result()
                        if arr is not None:
                            hour_cache[tok] = arr
                            if lats is None:
                                lats, lons = la, lo

                if lats is None:
                    continue

                ok_count = 0
                for pid in ready_pids:
                    try:
                        status, payload, packed, ptype_arr = compute_param_for_step(
                            all_configs[pid], step, hour_cache, lats, lons, target_date, chosen_run,
                            f000_missing_ok=f000_missing_ok,
                        )
                    except Exception as e:
                        print(f"  ❌ [{pid}] Compute error F{step:03d}: {e}", flush=True)
                        status, payload, packed, ptype_arr = "missing", None, None, None

                    if status in ("ok", "skip"):
                        states[pid].record_step_result(step, status, payload, packed, ptype_arr)
                        step_completed_params[step].add(pid)
                        ok_count += 1

                hour_cache.clear()
                for st in states.values():
                    st.advance_frontier()

                if ok_count > 0:
                    made_progress = True
                    any_step_processed = True
                    last_progress_at = time.monotonic()

                if len(step_completed_params[step]) == len(valid_keys):
                    step_done.add(step)
                    step_first_gap_seen.pop(step, None)
                    print(
                        f"  ⚡ [{batch_name}] F{step:03d} complete ({len(valid_keys)}/{len(valid_keys)} params, "
                        f"{len(needed_tokens)} files, {time.perf_counter() - t_step:.1f}s) | "
                        f"steps {len(step_done)}/{len(FORECAST_STEPS)}",
                        flush=True,
                    )
                elif ok_count > 0:
                    print(
                        f"  🔄 [{batch_name}] F{step:03d} partial ({len(step_completed_params[step])}/{len(valid_keys)} params) — waiting on remaining fields",
                        flush=True,
                    )

                _seal_ready_chunks(force_all=False)

            now_mono = time.monotonic()
            for step in FORECAST_STEPS:
                if step in step_done:
                    continue
                if step < highest_available:
                    first_seen = step_first_gap_seen.setdefault(step, now_mono)
                    if (now_mono - first_seen) >= GDPS_GAP_SKIP_SEC:
                        missing_pids = [p for p in valid_keys if p not in step_completed_params[step]]
                        print(
                            f"  ⚠️ [{batch_name}] Gap timeout ({GDPS_GAP_SKIP_SEC}s) on F{step:03d} "
                            f"while F{highest_available:03d} is live; skipping {len(missing_pids)} missing param(s).",
                            flush=True,
                        )
                        for pid in missing_pids:
                            states[pid].mark_step_skipped(step)
                            step_completed_params[step].add(pid)
                        step_done.add(step)
                        for st in states.values():
                            st.advance_frontier()
                        _seal_ready_chunks(force_all=False)

            if next_chunk_to_seal >= len(CHUNK_DEFINITIONS):
                break

            if not made_progress:
                idle = time.monotonic() - last_progress_at
                limit = GDPS_STALL_TIMEOUT_SEC if any_step_processed else GDPS_INITIAL_WAIT_SEC
                if idle >= limit:
                    print(
                        f"  ⏰ [{batch_name}] No new Datamart hours for {idle:.0f}s (limit {limit}s); "
                        f"flushing completed data and exiting ({len(step_done)}/{len(FORECAST_STEPS)} steps).",
                        flush=True,
                    )
                    _seal_ready_chunks(force_all=True)
                    break

                if poll_count == 1 or poll_count % 3 == 0:
                    next_missing = next((s for s in FORECAST_STEPS if s not in step_done), None)
                    print(
                        f"  ⏳ [{batch_name}] Waiting on Datamart (next F{next_missing:03d}, "
                        f"done {len(step_done)}/{len(FORECAST_STEPS)}, idle {idle:.0f}s/{limit}s)...",
                        flush=True,
                    )
                time.sleep(GDPS_POLL_INTERVAL_SEC)
    finally:
        for st in states.values():
            st.cleanup()
        shutil.rmtree(work_dir, ignore_errors=True)

    work = " | ".join(f"{k} {v[0]:.1f}s/{v[1]}x" for k, v in sorted(TIMINGS.items()))
    print(f"⏱️ [GDPS-AI {batch_name}] Finished in {time.perf_counter() - run_start:.1f}s || {work}", flush=True)


def run_live_gdps_cubes(target_date, chosen_run, batch_index=4):
    from cube_packer import CubeCoordinator, CUBE_LEVELS, OMEGA_LEVELS

    work_dir = os.path.join("/tmp", f"gdps_cubes_{target_date}_{chosen_run}z")
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir, ignore_errors=True)
    os.makedirs(work_dir, exist_ok=True)
    dl_tmp_dir = os.path.join(work_dir, "dl_tmp")
    os.makedirs(dl_tmp_dir, exist_ok=True)

    core_tokens = set()
    for l in CUBE_LEVELS:
        core_tokens.update([
            isbl("AirTemp", l), isbl("RelativeHumidity", l),
            isbl("WindU", l), isbl("WindV", l), isbl("GeopotentialHeight", l)
        ])
    for l in OMEGA_LEVELS:
        core_tokens.add(isbl("VerticalVelocity", l))
    sfc_tokens = {"Pressure_Sfc", "AirTemp_AGL-2m", "DewPoint_AGL-2m", "WindU_AGL-10m", "WindV_AGL-10m"}

    cube_coord = None
    step_done = set()
    step_first_gap_seen = {}
    next_chunk_to_seal = 0
    run_start = time.monotonic()
    last_progress_at = run_start
    any_step_processed = False

    def _seal_ready_chunks(force_all=False):
        nonlocal next_chunk_to_seal
        if cube_coord is None:
            return
        while next_chunk_to_seal < len(CHUNK_DEFINITIONS):
            c_idx = next_chunk_to_seal
            c_steps = CHUNK_DEFINITIONS[c_idx]
            if not force_all and any(s not in step_done for s in c_steps):
                break
            stage_dir = os.path.join(work_dir, f"stage_c{c_idx}")
            os.makedirs(stage_dir, exist_ok=True)
            n_tiles = cube_coord.seal_block_into_staging(c_idx, c_steps, stage_dir, gzip_threads=GZIP_THREADS)
            if n_tiles > 0:
                msg = f"GDPS {target_date} {chosen_run}z [cubes] block {c_idx} (F{c_steps[0]:03d}-F{c_steps[-1]:03d}, {n_tiles} tiles)"
                print(f"  📦 {msg}", flush=True)
                upload_chunk_commit_to_hf(stage_dir, msg, batch_index=batch_index)
            shutil.rmtree(stage_dir, ignore_errors=True)
            next_chunk_to_seal += 1

    try:
        while next_chunk_to_seal < len(CHUNK_DEFINITIONS):
            pending_steps = [s for s in FORECAST_STEPS if s not in step_done]
            if not pending_steps:
                _seal_ready_chunks(force_all=True)
                break

            listings = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as list_pool:
                futs = {list_pool.submit(list_datamart_step_tokens, target_date, chosen_run, s): s for s in pending_steps[:16]}
                for fut in concurrent.futures.as_completed(futs):
                    s = futs[fut]
                    b_url, toks = fut.result()
                    if b_url and toks:
                        listings[s] = (b_url, toks)

            highest_available = max(listings.keys()) if listings else -1
            made_progress = False

            for step in sorted(listings.keys()):
                base_url, avail_toks = listings[step]
                if not core_tokens.issubset(avail_toks):
                    continue

                needed = core_tokens | (sfc_tokens & avail_toks)
                hour_cache = {}
                lats, lons = None, None
                with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_DOWNLOAD_WORKERS) as dl_pool:
                    dl_futs = {
                        dl_pool.submit(fetch_and_decode_gdps_token, base_url, target_date, chosen_run, step, tok, dl_tmp_dir): tok
                        for tok in sorted(needed)
                    }
                    for fut in concurrent.futures.as_completed(dl_futs):
                        tok = dl_futs[fut]
                        arr, la, lo = fut.result()
                        if arr is not None:
                            hour_cache[tok] = arr
                            if lats is None:
                                lats, lons = la, lo

                if lats is None:
                    continue
                if cube_coord is None:
                    cube_coord = CubeCoordinator("gdps", target_date, chosen_run, (len(lats), len(lons)), work_dir, lon_max=179.85)

                fields = {}
                for l in CUBE_LEVELS:
                    l_int = int(l)
                    fields[("pl", "t", l_int)] = hour_cache.get(isbl("AirTemp", l))
                    fields[("pl", "r", l_int)] = hour_cache.get(isbl("RelativeHumidity", l))
                    fields[("pl", "u", l_int)] = hour_cache.get(isbl("WindU", l))
                    fields[("pl", "v", l_int)] = hour_cache.get(isbl("WindV", l))
                    fields[("pl", "gh", l_int)] = hour_cache.get(isbl("GeopotentialHeight", l))
                for l in OMEGA_LEVELS:
                    fields[("pl", "w", int(l))] = hour_cache.get(isbl("VerticalVelocity", l))
                fields[("sfc", "sp", None)] = hour_cache.get("Pressure_Sfc")
                fields[("sfc", "t2m", None)] = hour_cache.get("AirTemp_AGL-2m")
                fields[("sfc", "2d", None)] = hour_cache.get("DewPoint_AGL-2m")
                fields[("sfc", "10u", None)] = hour_cache.get("WindU_AGL-10m")
                fields[("sfc", "10v", None)] = hour_cache.get("WindV_AGL-10m")

                cube_coord.stage_step(step, fields)
                hour_cache.clear()
                fields.clear()
                step_done.add(step)
                step_first_gap_seen.pop(step, None)
                made_progress = True
                any_step_processed = True
                last_progress_at = time.monotonic()
                print(f"  🧊 [gdps-cube] Staged F{step:03d} ({len(step_done)}/{len(FORECAST_STEPS)})", flush=True)
                _seal_ready_chunks(force_all=False)

            now_mono = time.monotonic()
            for step in FORECAST_STEPS:
                if step not in step_done and step < highest_available:
                    first_seen = step_first_gap_seen.setdefault(step, now_mono)
                    if (now_mono - first_seen) >= GDPS_GAP_SKIP_SEC:
                        step_done.add(step)
                        _seal_ready_chunks(force_all=False)

            if not made_progress:
                idle = time.monotonic() - last_progress_at
                limit = GDPS_STALL_TIMEOUT_SEC if any_step_processed else GDPS_INITIAL_WAIT_SEC
                if idle >= limit:
                    _seal_ready_chunks(force_all=True)
                    break
                time.sleep(GDPS_POLL_INTERVAL_SEC)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    target_params = []
    custom_run = None
    custom_date = None
    run_prune = False
    batch_name = "batch"
    batch_index = 0
    cubes_only = False

    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--run" and i + 1 < len(args):
            custom_run = args[i + 1]
            i += 2
        elif args[i] == "--date" and i + 1 < len(args):
            custom_date = args[i + 1]
            i += 2
        elif args[i] == "--batch-name" and i + 1 < len(args):
            batch_name = args[i + 1]
            i += 2
        elif args[i] == "--batch-index" and i + 1 < len(args):
            batch_index = int(args[i + 1])
            i += 2
        elif args[i] == "--prune":
            run_prune = True
            i += 1
        elif args[i] == "--no-prune":
            run_prune = False
            i += 1
        elif args[i] == "--cubes-only":
            cubes_only = True
            i += 1
        else:
            target_params.append(args[i])
            i += 1

    if cubes_only:
        chosen_run, target_date = resolve_run_cycle(custom_run, custom_date)
        run_live_gdps_cubes(target_date=target_date, chosen_run=chosen_run, batch_index=batch_index)
        sys.exit(0)

    if not target_params:
        target_params = list(load_all_parameter_configs().keys())

    chosen_run, target_date = resolve_run_cycle(custom_run, custom_date)
    t_run = time.perf_counter()

    run_live_gdps_batch(
        target_params,
        target_date=target_date,
        chosen_run=chosen_run,
        batch_name=batch_name,
        batch_index=batch_index,
    )

    if run_prune:
        prune_old_huggingface_runs(days_to_keep=3)

    print(f"\n🎉 GDPS-AI BATCH '{batch_name}' COMPLETED in {time.perf_counter() - t_run:.1f}s!", flush=True)
