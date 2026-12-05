import urllib.request
import urllib.error
import json
from datetime import date, timedelta
from pathlib import Path

START_YEAR = 1985
END_YEAR = 2025

LOCATION = [
    {"name": "Brocken", "latitude": 51.7991, "longitude": 10.6156},
    {"name": "Husum", "latitude": 54.4841, "longitude": 9.0600},
    {"name": "Helgoland", "latitude": 54.1833, "longitude": 7.8833},
    {"name": "Schwäbische-alb", "latitude": 48.5000, "longitude": 9.5000},
    {"name": "Rostock", "latitude": 54.0833, "longitude": 12.1333},
    {"name": "Münster", "latitude": 51.9607, "longitude": 7.6261},
    {"name": "Kempten", "latitude": 47.7261, "longitude": 10.3139},
    {"name": "Mannheim", "latitude": 49.4875, "longitude": 8.4660},
    {"name": "Garmisch-Partenkirchen", "latitude": 47.4925, "longitude": 11.0950},
    {"name": "Köln", "latitude": 50.9375, "longitude": 6.9603},
    {"name": "Pforzheim", "latitude": 48.8925, "longitude": 8.6947},
    {"name": "Kap Arkona", "latitude": 54.6333, "longitude": 13.4333},
    {"name": "Lindenberg", "latitude": 51.8417, "longitude": 12.5233},
    {"name": "Lausitz", "latitude": 51.5000, "longitude": 14.1667},
    {"name": "Erfurt", "latitude": 50.9833, "longitude": 11.0333},
    {"name": "Wasserkuppe", "latitude": 50.4970, "longitude": 9.9417},
    {"name": "Feldberg", "latitude": 47.9211, "longitude": 8.0036},
    {"name": "Zugspitze", "latitude": 47.4211, "longitude": 10.9856},
    {"name": "Regensburg", "latitude": 49.0139, "longitude": 12.1016},
    {"name": "Lüneburg", "latitude": 53.2500, "longitude": 10.4167},
    ]

OUTPUT_DIR = Path(__file__).parent

def get_url(latitude, longitude, year):
    # Archiv-API hat einige Tage Verzögerung, daher Enddatum begrenzen
    end = min(date(year, 12, 31), date.today() - timedelta(days=5))
    return (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={latitude}&longitude={longitude}&"
        f"start_date={year}-01-01&end_date={end.isoformat()}&"
        f"hourly=wind_gusts_10m"
    )

def fetch_year_max(latitude, longitude, year):
    # Jahr liegt komplett außerhalb des verfügbaren Zeitraums
    if date(year, 1, 1) > date.today() - timedelta(days=5):
        return None
    url = get_url(latitude, longitude, year)
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = json.loads(response.read())
    except urllib.error.HTTPError as e:
        print(f"HTTP-Fehler {e.code} für {year} ({latitude}, {longitude}): {e.read().decode(errors='ignore')}")
        return None
    except urllib.error.URLError as e:
        print(f"Netzwerkfehler für {year} ({latitude}, {longitude}): {e.reason}")
        return None
    wind_gusts = data.get("hourly", {}).get("wind_gusts_10m", [])
    values = [v for v in wind_gusts if v is not None]
    return max(values) if values else None
        
def download_maxima():
    for location in LOCATION:
        name = location["name"]
        latitude = location["latitude"]
        longitude = location["longitude"]
        maxima = []
        for year in range(START_YEAR, END_YEAR + 1):
            max_gust = fetch_year_max(latitude, longitude, year)
            if max_gust is not None:
                maxima.append({"year": year, "max_wind_gust": max_gust})
        output_file = OUTPUT_DIR / f"{name.replace(' ', '_')}_maxima.json"
        with open(output_file, "w") as f:
            json.dump(maxima, f, indent=4)
        print(f"Saved maxima for {name} to {output_file}")

if __name__ == "__main__":
    download_maxima()