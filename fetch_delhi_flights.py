import requests
import pandas as pd
import matplotlib.pyplot as plt
import time
from datetime import datetime
# Delhi Airport ICAO code
AIRPORT_ICAO = "VIDP"
def fetch_flights():
    """Fetch live aircraft data near Delhi airport using OpenSky Network API"""
    url = "https://opensky-network.org/api/states/all"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        flights = []
        for state in data.get('states', []):
            icao24 = state[0]
            callsign = state[1]
            country = state[2]
            longitude = state[5]
            latitude = state[6]
            altitude = state[7]
            velocity = state[9]
            vertical_rate = state[11]
            if (longitude and latitude and
                    28.4 <= latitude <= 28.7 and
                    76.8 <= longitude <= 77.4):
                flights.append({
                    'icao24': icao24,
                    'callsign': callsign,
                    'country': country,
                    'latitude': latitude,
                    'longitude': longitude,
                    'altitude_m': altitude,
                    'altitude_ft': round(altitude * 3.28084, 1) if altitude else None,
                    'velocity_kph': round(velocity * 3.6, 1) if velocity else None,
                    'vertical_rate': vertical_rate
                })
        return flights, data.get('time')
    except Exception as e:
        print(f"Error fetching data: {e}")
        return [], None


def plot_flights(flights):
    """Plot flights on a map scatter plot"""
    if not flights:
        print("No flights found in Delhi area")
        return
    df = pd.DataFrame(flights)
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(
        df['longitude'],
        df['latitude'],
       cmap='viridis',
        s=100,
        alpha=0.7,
        edgecolors='black'
    )
    cbar = plt.colorbar(scatter)
    cbar.set_label('Altitude (ft)', fontsize=12)

    for _, row in df.iterrows():
        if row['callsign']:
            plt.annotate(
                row['callsign'].strip(),
                (row['longitude'], row['latitude']),
                fontsize=8,
                alpha=0.8
            )
    plt.xlabel('Longitude', fontsize=12)
    plt.ylabel('Latitude', fontsize=12)
    plt.title(f'Delhi Airport (VIDP) - Live Traffic\n{len(flights)} aircraft/vehicles detected', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"data/delhi_flights_{timestamp}.png"
    plt.savefig(filename)
    print(f"Plot saved to {filename}")
    return df

def main():
    print("=" * 50)
    print("Aaradhya Aircraft Safety - Delhi Airport Tracker")
    print("=" * 50)

    print("\nFetching live flight data...")
    flights, timestamp = fetch_flights()

    if timestamp:
        print(f"Data timestamp: {datetime.fromtimestamp(timestamp)}")

    print(f"\nFound {len(flights)} aircraft/vehicles near Delhi")

    if flights:
        df = plot_flights(flights)
        print("\nFlight Details:")
        print(df[['callsign', 'latitude', 'longitude', 'altitude_ft', 'velocity_kph']].to_string(index=False))
    else:
        print("No traffic detected in Delhi area at this time")


if __name__ == '__main__':
    main()