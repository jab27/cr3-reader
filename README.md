# cr3read

Lille Python-program der læser en Canon `.CR3`-fil og giver de synlige sensorpixels som et 16-bit Bayer-array, plus sortniveau, hvidniveau, mønster og kamerahvidbalance.

Programmet pakker kun den komprimerede sensor ud. Det fremkalder ikke billedet og laver ikke et RGB-billede.

## Installation

```powershell
py -3 -m venv .venv
.venv\Scripts\python -m pip install -e .
```

## Brug

Metadata for det synlige Bayer-felt, og en liste over filens øvrige sektioner:

```powershell
.venv\Scripts\python -m cr3read foto.CR3
```

Gem selve arrayet. Metadata skrives stadig på skærmen:

```powershell
.venv\Scripts\python -m cr3read foto.CR3 --npy bayer.npy
```

Fra Python:

```python
from cr3read import load_cr3

frame = load_cr3("foto.CR3")
frame.bayer            # uint16, form (højde, bredde)
frame.pattern          # for eksempel "RGGB"
frame.channel_order    # LibRaws kanalrækkefølge, for eksempel "RGBG"
frame.black_level      # fire tal i channel_order
frame.white_level
frame.white_balance    # fire tal i channel_order
```

`black_level` og `white_balance` følger `channel_order`, ikke det rumlige `pattern`.

## Test

```powershell
.venv\Scripts\python -m unittest discover -s tests
```

Testene dækker mønster-afkodning, en manglende fil og CR3-filerne i `TestImages`. De billeder er lokale og kommer ikke med i git.
