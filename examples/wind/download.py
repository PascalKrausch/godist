import urllib.request
import json
from pathlib import Path

START_DATE = "2023-01-01"
END_DATE = "2025-12-31"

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

def get_url(latitude, longitude):
    return (
        f"https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={latitude}&longitude={longitude}&"
        f"start_date={START_DATE}&end_date={END_DATE}&"
        f"hourly=wind_speed_10m"
    )

OUTPUT_DIR = Path(__file__).parent

def download_wind_json(name, latitude, longitude):
    print(f"Lade Winddaten für '{name}' als JSON herunter...")
    url = get_url(latitude, longitude)
    req = urllib.request.Request(url, headers={"User-Agent": "Godist-Example-Downloader"})

    with urllib.request.urlopen(req) as response:
        raw_data = response.read().decode("utf-8")

    parsed_json = json.loads(raw_data)

    output_file = OUTPUT_DIR / f"wind_{name}_2023_2025.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(parsed_json, f, indent=2)

    print(f"Gespeichert in {output_file.resolve()} ({len(parsed_json['hourly']['wind_speed_10m'])} Datenpunkte).")


if __name__ == "__main__":
    for location in LOCATION:
        download_wind_json(location["name"], location["latitude"], location["longitude"])