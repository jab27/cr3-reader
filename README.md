# cr3read

Read a Canon `.CR3` file and look at the pictures inside it.

The program unpacks the visible sensor pixels as a 16-bit Bayer array, together with the black level, white level, Bayer pattern, and camera white balance. A window can then show that sensor data, a color rendering, the embedded JPEGs, the file sections, and the metadata.

## Installation

```powershell
py -3 -m venv .venv
.venv\Scripts\python -m pip install -e .
```

The Metadata tab reads tags with ExifTool. The program looks for it at `C:\Program Files\exif-tool\exiftool.exe`.

## Command line

Print the sensor facts and a list of the other sections in the file:

```powershell
.venv\Scripts\python -m cr3read photo.CR3
```

Save the Bayer array as well. The same report is still printed:

```powershell
.venv\Scripts\python -m cr3read photo.CR3 --npy bayer.npy
```

Open the window on that file:

```powershell
.venv\Scripts\python -m cr3read photo.CR3 --show
```

With no path, the window opens on the folder browser. Add `--dual` to start on Bayer A when the file has a CRX_DUAL track.

## Window

A file without dual pixel has Bayer and RAW, then the embedded JPEGs. A dual-pixel file has Bayer A+B, Bayer A, RAW A+B, and RAW A before the JPEGs. Contents, Sensor, Metadata, and Help follow the pictures.

On Bayer, **Gamma 2.2** brightens the preview and **Show clip** marks pixels that sit on the black or white edge. Purple is black clip and yellow is white clip. On RAW, the color space and demosaic method can be changed. The wheel zooms around the pointer. Shift-drag marks an area, and the numbers at the bottom are that pixel or the average of the selection. Ctrl+0 fits the picture and Ctrl+1 is 100%. F5 reloads the folder list.

## Screenshots

Bayer A+B from a dual-pixel CR3, with gamma and clip turned on. Clipped samples are purple or yellow.

![Bayer A+B with gamma and clip](docs/bayer-ab.png)

Metadata from the same file. The table in the program is longer. This picture leaves out the owner name, serial numbers, and similar fields.

![Metadata](docs/metadata.png)

## Python

```python
from cr3read import load_cr3

frame = load_cr3("photo.CR3")
frame.bayer            # uint16, shape (height, width)
frame.pattern          # for example "RGGB"
frame.channel_order    # LibRaw channel order, for example "RGBG"
frame.black_level      # four numbers in channel_order
frame.white_level
frame.white_balance    # four numbers in channel_order
```

`black_level` and `white_balance` follow `channel_order`, not the spatial `pattern`.

## Tests

```powershell
.venv\Scripts\python -m unittest discover -s tests
```

The tests cover pattern decoding, a missing file, and the CR3 files in `TestImages`. Those pictures stay on this machine and are not part of the git history.
