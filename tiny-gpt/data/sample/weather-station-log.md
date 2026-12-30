# Weather Station Build Log

A small project: a temperature and humidity sensor on the balcony, sending readings to a laptop
every ten minutes.

## Parts

- a small microcontroller board with Wi-Fi
- a temperature and humidity sensor
- a USB power supply and a short cable
- a plastic box with holes drilled in the bottom, so air can flow

## Day 1: wiring

The sensor has four pins, but only three are needed: power, ground and data. I used a breadboard
first so nothing had to be soldered until the wiring worked.

## Day 2: the first readings

The code reads the sensor and prints one line per measurement:

```text
2026-05-03 08:00  temp=14.2  humidity=71
2026-05-03 08:10  temp=14.6  humidity=69
2026-05-03 08:20  temp=15.1  humidity=66
```

## Day 3: settings file

All the settings live in one JSON file, so I can change them without touching the code:

```json
{
  "interval_minutes": 10,
  "location": "balcony",
  "units": "celsius",
  "log_file": "readings.csv"
}
```

The program loads it like this:

```python
import json

with open("config.json", encoding="utf-8") as f:
    config = json.load(f)

interval = config["interval_minutes"] * 60
print(f"logging every {interval} seconds to {config['log_file']}")
```

## Day 5: a problem

In direct sun the box heated up and the readings jumped to 31 °C on a 19 °C day. Moving the box
to the shaded side of the balcony and painting it white fixed most of the difference.

## A week of readings

| Day       | Low (°C) | High (°C) | Average humidity (%) |
|-----------|----------|-----------|----------------------|
| Monday    | 9.8      | 17.4      | 72                   |
| Tuesday   | 10.5     | 18.9      | 68                   |
| Wednesday | 11.2     | 16.0      | 81                   |
| Thursday  | 8.9      | 15.2      | 85                   |
| Friday    | 9.4      | 19.7      | 63                   |

## Ideas for later

- Add a pressure sensor to see storms coming.
- Draw a simple chart of the last seven days.
- Send a message to my phone when it is likely to freeze overnight.

Building something small and finishing it is more satisfying than planning something big forever.
