"""Delhi airport research-image tracker (experimental, not operational safety).

Run once without using the network:
    python delhi_tracker_research.py --demo

Run live, with a PyCharm/Tk window:
    python delhi_tracker_research.py

Outputs:
    data/overview/             Existing-style live dashboard screenshots
    data/research_surface/     Marker-only surface-state images (MODEL INPUT)
    data/research_all/         Marker-only surface + airborne images (OPTIONAL INPUT)
    data/reference_only/       JSON reference labels for validation ONLY (NOT MODEL INPUT)
    data/demo/                 Marked synthetic demonstration, not real observations

No CSV files are generated. Any plotted runway/taxiway rectangles in the
human-facing overview are schematic and are NOT used in research-image data.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from PIL import Image, ImageDraw, PngImagePlugin

import matplotlib
matplotlib.use(os.getenv('MPLBACKEND', 'Agg' if '--demo' in sys.argv else 'TkAgg'))
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# The existing overview uses a broad Delhi-area view.
DELHI_LAMIN = 28.4
DELHI_LAMAX = 28.7
DELHI_LOMIN = 76.8
DELHI_LOMAX = 77.4

# Research image: FIXED, metric local viewport near the airport.
# Approx. 4.4 m per image pixel is a *rendering* resolution, NOT GPS accuracy.
CENTER_LAT, CENTER_LON = 28.5565, 77.1000
VIEW_WIDTH_M, VIEW_HEIGHT_M = 9000.0, 6750.0
RESEARCH_W, RESEARCH_H = 2048, 1536
MARKER_RADIUS_PX = 3

# Protect anonymous API credits: one small-area /states/all request costs
# one credit; 30 seconds is ~120 requests/hour, up to quota limits.
REFRESH_SECONDS = 30
MAX_POSITION_AGE_SECONDS = 20

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
OVERVIEW_DIR = DATA_DIR / 'overview'
SURFACE_DIR = DATA_DIR / 'research_surface'
ALL_DIR = DATA_DIR / 'research_all'
REFERENCE_DIR = DATA_DIR / 'reference_only'
DEMO_DIR = DATA_DIR / 'demo'
for folder in (OVERVIEW_DIR, SURFACE_DIR, ALL_DIR, REFERENCE_DIR, DEMO_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# RGB colours deliberately exact and easily segmented by OpenCV.
BACKGROUND = (0, 0, 0)
GROUND_AIRCRAFT = (255, 32, 32)
REPORTED_VEHICLE = (32, 255, 64)
AIRBORNE = (32, 224, 255)

METRES_PER_DEGREE_LAT = 111132.0
METRES_PER_DEGREE_LON = 111320.0 * math.cos(math.radians(CENTER_LAT))
METRES_PER_PIXEL_X = VIEW_WIDTH_M / (RESEARCH_W - 1)
METRES_PER_PIXEL_Y = VIEW_HEIGHT_M / (RESEARCH_H - 1)


def metric_xy(lat: float, lon: float) -> tuple[float, float]:
    east_m = (lon - CENTER_LON) * METRES_PER_DEGREE_LON
    north_m = (lat - CENTER_LAT) * METRES_PER_DEGREE_LAT
    return east_m, north_m


def project_pixel(lat: float, lon: float) -> tuple[int, int] | None:
    east_m, north_m = metric_xy(lat, lon)
    px = round((east_m / VIEW_WIDTH_M + 0.5) * (RESEARCH_W - 1))
    py = round((0.5 - north_m / VIEW_HEIGHT_M) * (RESEARCH_H - 1))
    if not (MARKER_RADIUS_PX <= px < RESEARCH_W - MARKER_RADIUS_PX and
            MARKER_RADIUS_PX <= py < RESEARCH_H - MARKER_RADIUS_PX):
        return None
    return px, py


def dt_name(server_time: int) -> str:
    return datetime.fromtimestamp(server_time, timezone.utc).strftime('%Y%m%d_%H%M%S_UTC')


class OpenSkyClient:
    """Minimal client. Optional OAuth2 credentials via environment variables."""

    def __init__(self):
        self.session = requests.Session()
        self.client_id = os.getenv('OPENSKY_CLIENT_ID')
        self.client_secret = os.getenv('OPENSKY_CLIENT_SECRET')
        self._token = None
        self._token_expires = 0.0

    def _headers(self):
        if not (self.client_id and self.client_secret):
            return {}
        if time.monotonic() >= self._token_expires:
            url = ('https://auth.opensky-network.org/auth/realms/'
                   'opensky-network/protocol/openid-connect/token')
            r = self.session.post(url, data={
                'grant_type': 'client_credentials',
                'client_id': self.client_id,
                'client_secret': self.client_secret,
            }, timeout=15)
            r.raise_for_status()
            payload = r.json()
            self._token = payload['access_token']
            self._token_expires = time.monotonic() + max(30, int(payload.get('expires_in', 300)) - 60)
        return {'Authorization': f'Bearer {self._token}'}

    def fetch(self):
        """Return (fresh states, API state time, retry_seconds). None => failure.

        Do not turn an API failure into an image representing an empty airport.
        """
        params = dict(lamin=DELHI_LAMIN, lamax=DELHI_LAMAX,
                      lomin=DELHI_LOMIN, lomax=DELHI_LOMAX, extended=1)
        try:
            response = self.session.get(
                'https://opensky-network.org/api/states/all',
                params=params, headers=self._headers(), timeout=20)
            if response.status_code == 429:
                retry = response.headers.get('X-Rate-Limit-Retry-After-Seconds',
                                             response.headers.get('Retry-After', '300'))
                try:
                    retry_seconds = max(60, int(float(retry)))
                except (TypeError, ValueError):
                    retry_seconds = 300
                print(f'OpenSky quota/rate limit reached. Retry after {retry_seconds}s.')
                return None, None, retry_seconds
            response.raise_for_status()
            payload = response.json()
            server_time = payload.get('time')
            if not isinstance(server_time, int):
                raise ValueError('OpenSky response omitted a valid state timestamp')
            flights = []
            for s in payload.get('states') or []:
                if len(s) < 11 or s[5] is None or s[6] is None:
                    continue
                pos_time = s[3]
                if pos_time is None or not (0 <= server_time - pos_time <= MAX_POSITION_AGE_SECONDS):
                    continue
                lat, lon = float(s[6]), float(s[5])
                if not (DELHI_LAMIN <= lat <= DELHI_LAMAX and
                        DELHI_LOMIN <= lon <= DELHI_LOMAX):
                    continue
                category = s[17] if len(s) > 17 else None
                is_vehicle = category in (16, 17)
                kind = ('vehicle' if is_vehicle else
                        'surface_aircraft' if s[8] is True else 'airborne')
                flights.append({
                    'icao24': s[0], 'callsign': (s[1] or '').strip(),
                    'latitude': lat, 'longitude': lon,
                    'altitude_ft': None if s[7] is None else float(s[7]) * 3.28084,
                    'velocity_mps': None if s[9] is None else float(s[9]),
                    'true_track_deg': s[10],
                    'on_ground': bool(s[8]), 'category': category, 'kind': kind,
                    'time_position': pos_time, 'last_contact': s[4],
                })
            return flights, server_time, 0
        except (requests.RequestException, ValueError, KeyError) as exc:
            print(f'OpenSky request failed (no snapshot saved): {exc}')
            return None, None, 60


def write_research_image(flights, server_time, surface_only: bool):
    """Clean PNG with exact colours; no text, legends, runway, grid or axes."""
    folder = SURFACE_DIR if surface_only else ALL_DIR
    file_stem = ('surface_' if surface_only else 'all_') + dt_name(server_time)
    output = folder / f'{file_stem}.png'
    image = Image.new('RGB', (RESEARCH_W, RESEARCH_H), BACKGROUND)
    pen = ImageDraw.Draw(image)
    visible = []
    for f in flights:
        if surface_only and f['kind'] == 'airborne':
            continue
        xy = project_pixel(f['latitude'], f['longitude'])
        if xy is None:
            continue
        color = {'surface_aircraft': GROUND_AIRCRAFT,
                 'vehicle': REPORTED_VEHICLE,
                 'airborne': AIRBORNE}[f['kind']]
        px, py = xy
        r = MARKER_RADIUS_PX
        pen.ellipse((px-r, py-r, px+r, py+r), fill=color)
        visible.append({**f, 'pixel_x': px, 'pixel_y': py})

    meta = PngImagePlugin.PngInfo()
    meta.add_text('source', 'OpenSky /states/all (research rendering; NOT CCTV)')
    meta.add_text('api_time_utc', dt_name(server_time))
    meta.add_text('center_latlon', f'{CENTER_LAT},{CENTER_LON}')
    meta.add_text('view_width_height_m', f'{VIEW_WIDTH_M},{VIEW_HEIGHT_M}')
    meta.add_text('metres_per_pixel', f'{METRES_PER_PIXEL_X:.6f},{METRES_PER_PIXEL_Y:.6f}')
    meta.add_text('colors', 'ground=(255,32,32); vehicle=(32,255,64); air=(32,224,255)')
    image.save(output, pnginfo=meta, optimize=True)
    return output, visible


def save_images(flights, server_time):
    """Model input is PNGs. JSON is held aside solely for verification/audit."""
    surface_path, surf = write_research_image(flights, server_time, True)
    all_path, everyone = write_research_image(flights, server_time, False)
    truth_path = REFERENCE_DIR / f'reference_{dt_name(server_time)}.json'
    with truth_path.open('w', encoding='utf-8') as stream:
        json.dump({
            'provenance': 'OpenSky live response; evaluation reference only',
            'api_time_unix': server_time,
            'timestamp_utc': dt_name(server_time),
            'image_surface': surface_path.name,
            'image_all': all_path.name,
            'image_dimensions': [RESEARCH_W, RESEARCH_H],
            'metres_per_pixel': [METRES_PER_PIXEL_X, METRES_PER_PIXEL_Y],
            'objects_in_research_view': everyone,
            'surface_objects_in_view': len(surf)
        }, stream, indent=2)
    return surface_path, all_path, len(surf), len(everyone)


def draw_base(fig, ax):
    fig.set_facecolor('#1a1a2e')
    ax.set_facecolor('#1a1a2e')
    ax.set_xlim(76.85, 77.45)
    ax.set_ylim(28.40, 28.65)
    ax.set_xlabel('Longitude', color='yellow')
    ax.set_ylabel('Latitude', color='yellow')
    ax.tick_params(colors='yellow')
    ax.grid(True, alpha=0.3, color='gray')
    ax.scatter(CENTER_LON, CENTER_LAT, color='#ffd700', s=150, marker='*',
               label='Airport reference', zorder=7)
    # Original rough rectangles preserved for display continuity ONLY.
    ax.add_patch(patches.Rectangle((77.078, 28.545), .06, .025, fill=False,
                                   edgecolor='cyan', lw=2, ls='--', label='Runway schematic'))
    ax.add_patch(patches.Rectangle((77.085, 28.540), .05, .02, fill=False,
                                   edgecolor='orange', lw=2, ls=':', label='Taxiway schematic'))


def update_overview(fig, ax, flights, server_time):
    previous_colorbar = getattr(fig, '_altitude_colorbar', None)
    if previous_colorbar is not None:
        previous_colorbar.remove()
        fig._altitude_colorbar = None
    ax.clear()
    draw_base(fig, ax)
    surface = [f for f in flights if f['kind'] == 'surface_aircraft']
    vehicle = [f for f in flights if f['kind'] == 'vehicle']
    airborne = [f for f in flights if f['kind'] == 'airborne']
    if surface:
        ax.scatter([f['longitude'] for f in surface], [f['latitude'] for f in surface],
                   c='#ff0000', s=100, marker='s', edgecolors='yellow',
                   label=f'Surface-reported aircraft ({len(surface)})', zorder=6)
    if vehicle:
        ax.scatter([f['longitude'] for f in vehicle], [f['latitude'] for f in vehicle],
                   c='#00ff80', s=100, marker='D', edgecolors='white',
                   label=f'Categorized surface vehicles ({len(vehicle)})', zorder=6)
    if airborne:
        heights = [f['altitude_ft'] if f['altitude_ft'] is not None else 0.0
                   for f in airborne]
        air_scatter = ax.scatter([f['longitude'] for f in airborne],
                   [f['latitude'] for f in airborne],
                   c=heights, cmap='plasma', s=80, marker='o', edgecolors='cyan',
                   label=f'Airborne ({len(airborne)})', zorder=6)
        fig._altitude_colorbar = fig.colorbar(air_scatter, ax=ax, shrink=0.7, pad=0.02)
        fig._altitude_colorbar.set_label('Altitude (ft)', color='yellow')
        fig._altitude_colorbar.ax.tick_params(colors='yellow')
    shown_time = datetime.fromtimestamp(server_time, timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    ax.set_title(f'Delhi live traffic (OpenSky) — {shown_time}\n'
                 f'Surface aircraft: {len(surface)}  Vehicles: {len(vehicle)}  Air: {len(airborne)}',
                 color='yellow', fontweight='bold')
    ax.legend(loc='upper left', facecolor='#1a1a2e', edgecolor='yellow',
              labelcolor='yellow', fontsize=9)
    fig.canvas.draw_idle()
    fig.canvas.flush_events()
    out = OVERVIEW_DIR / f'overview_{dt_name(server_time)}.png'
    fig.savefig(out, dpi=100, facecolor=fig.get_facecolor())
    return out


def responsive_sleep(fig, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not plt.fignum_exists(fig.number):
            return False
        fig.canvas.start_event_loop(min(0.2, end-time.monotonic()))
    return True


def make_demo():
    """Offline geometry and PNG format check. DEMO DATA, not genuine OpenSky."""
    print('Offline DEMO. Do not combine these synthetic PNGs with observed data.')
    for t in range(6):
        now = 1793450000 + 12 * t  # arbitrary UTC timestamps
        synthetic = [
            dict(icao24='demo-1', callsign='DEMO1', kind='surface_aircraft',
                 latitude=CENTER_LAT + 0.0012, longitude=CENTER_LON - .015 + .0015*t,
                 time_position=now, last_contact=now, altitude_ft=0,
                 velocity_mps=12.2, true_track_deg=90, on_ground=True, category=None),
            dict(icao24='demo-2', callsign='DEMO2', kind='surface_aircraft',
                 latitude=CENTER_LAT - 0.0012, longitude=CENTER_LON + .015 - .0015*t,
                 time_position=now, last_contact=now, altitude_ft=0,
                 velocity_mps=12.2, true_track_deg=270, on_ground=True, category=None),
            dict(icao24='demo-3', callsign='DEMO3', kind='airborne',
                 latitude=CENTER_LAT + .015, longitude=CENTER_LON + 0.001*t,
                 time_position=now, last_contact=now, altitude_ft=1500,
                 velocity_mps=25, true_track_deg=90, on_ground=False, category=None),
        ]
        # Put the self-test images in the explicitly labelled demo directory.
        for kind in ('surface', 'all'):
            image = Image.new('RGB', (RESEARCH_W, RESEARCH_H), BACKGROUND)
            pen = ImageDraw.Draw(image)
            for f in synthetic:
                if kind == 'surface' and f['kind'] == 'airborne':
                    continue
                xy = project_pixel(f['latitude'], f['longitude'])
                if xy:
                    px, py = xy
                    pen.ellipse((px-3,py-3,px+3,py+3),
                                fill=GROUND_AIRCRAFT if f['on_ground'] else AIRBORNE)
            path = DEMO_DIR / f'DEMO_{kind}_{dt_name(now)}.png'
            image.save(path)
    print(f'Saved 12 clearly labelled synthetic PNGs to: {DEMO_DIR}')
    print(f'Scale ~{METRES_PER_PIXEL_X:.2f} m/px × {METRES_PER_PIXEL_Y:.2f} m/px.')


def main():
    if '--demo' in sys.argv:
        make_demo()
        return
    print('Delhi OpenSky research image generator — NOT an airport safety system')
    print(f'Surface research scale: {METRES_PER_PIXEL_X:.2f}m/px × {METRES_PER_PIXEL_Y:.2f}m/px')
    print('Image-only ML source: data/research_surface/ (plus optional research_all/)')
    print('JSON reference labels must NOT be used as model input.')
    print('Source-based precision and coverage are NOT improved by re-rendering.')
    client = OpenSkyClient()
    plt.ion()
    fig, ax = plt.subplots(figsize=(12,9), facecolor='#1a1a2e')
    draw_base(fig,ax)
    plt.show(block=False)
    latest_api_time = None
    try:
        while plt.fignum_exists(fig.number):
            flights, server_time, retry_seconds = client.fetch()
            if flights is not None and server_time != latest_api_time:
                latest_api_time = server_time
                surface_path, all_path, ground_count, all_count = save_images(flights, server_time)
                overview = update_overview(fig, ax, flights, server_time)
                print(f'{dt_name(server_time)}: surface={ground_count}, total-in-viewport={all_count}')
                print('  model input:', surface_path, '\n  optional:', all_path)
            elif flights is not None:
                print('Duplicate API snapshot timestamp; not saving a second copy.')
            if not responsive_sleep(fig, max(REFRESH_SECONDS, retry_seconds)):
                break
    except KeyboardInterrupt:
        print('Stopped by user.')
    finally:
        plt.close('all')


if __name__ == '__main__':
    main()
