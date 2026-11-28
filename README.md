# ESP32 Sprite Maker

A small model on an ESP32-S3 that draws new 16 x 16 pixel-art game characters, one
pixel at a time, on the M5Stack CoreS3. Pick a knight, a slime or a ghost, and watch a
sprite nobody has drawn before appear in about 18 seconds.

![Sprites drawn by the model](docs/sprites.png)

*Rows: knight, wizard, witch, robot, slime, ghost, dragon, skeleton, zombie, goblin,
pirate, ninja, alien, cat, frog, monster.*

| Pick a character | Drawn on the device |
|---|---|
| ![](docs/device-picker.png) | ![](docs/device-sprite.png) |

## The model

The trained model is in this repo: **`firmware/model/model.bin`** (0.38 MB), with
`firmware/model/tokenizer.json` (its 32-colour palette and character tokens). Clone the
repo and you have everything needed to run it: on a computer, a CoreS3, or any ESP32-S3
with PSRAM (see [Run it](#run-it)). Nothing else to download.

The same files, with a model card, are on Hugging Face:
[jmclean/esp32-sprite-maker](https://huggingface.co/jmclean/esp32-sprite-maker).

`model.bin` is the device format: 4-bit weights in the layout from
[slvDev/esp32-ai](https://github.com/slvDev/esp32-ai), which its inference code
(`firmware/src/llm.h`) and `host/draw.c` both read.

To fine-tune it further (new characters, say), start from the full-precision weights in
**`weights/sprite-maker.safetensors`** (2.9 MB). They are safetensors rather than a
PyTorch checkpoint because a checkpoint is a Python pickle that can run code when loaded.
`training/weights.py` turns them into a checkpoint that training can start from:

```bash
$ESP32AI/.venv/bin/python training/weights.py checkpoint weights/sprite-maker.safetensors $ESP32AI/runs/start.pt
```

Then train with `ESP32AI_INIT=runs/start.pt` (see [Train it yourself](#train-it-yourself)).

## How it works

- **One sprite is 256 tokens:** a character token, then 256 pixels in rows, each pixel one
  of 33 tokens (transparent or one of 32 colours). The model writes them in order, like a
  language model writing words, and the device draws each pixel as it is written.
- **The model** is a 717,000-parameter transformer (0.38 MB at 4 bits a weight) in the
  per-layer-embedding layout from [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai),
  whose inference code runs it on the ESP32-S3.
- **Trained in two stages** on the [Pixel Art Atlas](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m)
  (1.4 million 16 x 16 sprites, CC0):
  1. all 1.4 million sprites, so it learns what makes pixel art look right: outlines,
     shading, solid shapes;
  2. a short fine-tune on the 36,000 character sprites, so each character token means its
     character. Without it, a "skeleton" came out as a skeleton about 3 times in 8.
- **A fixed 32-colour palette**, fitted to the sprites' colours (`training/palette32.npy`).

### How good is it?

Checked on 2,000 sprites drawn by `host/draw.c` (the device model and arithmetic), with `training/eval_sprites.py`:

- **Copies of training sprites:** none. Not one of 2,000 sprites is an exact or near copy (13 pixels or fewer different) of a training sprite of the same character; the closest typically differs by about 110 of 256 pixels.
- **Does each character look like itself?** Scored by a small classifier trained on the
  real sprites (87% on held-out real sprites, the ceiling for these scores):

| Character | Looks like itself | Most often mistaken for |
|---|---|---|
| slime | 96% | monster |
| cat | 82% | monster |
| knight | 68% | monster |
| skeleton | 65% | knight |
| dragon | 62% | monster |
| robot | 58% | knight |
| ghost | 57% | slime |
| frog | 54% | monster |
| ninja | 51% | pirate |
| monster | 51% | slime |
| witch | 50% | wizard |
| pirate | 50% | ninja |
| alien | 36% | monster |
| wizard | 35% | witch |
| zombie | 28% | monster |
| goblin | 19% | knight |

Some mix-ups are between characters that look alike (wizard and witch, pirate and ninja). Goblins, zombies, wizards and aliens are the weakest.

## Run it

### On a computer (no ESP32 needed)

`host/draw.c` loads the same model file and runs the same inference code as the device,
with the same 8-bit arithmetic, and saves a PNG. It only needs a C compiler. From the repo
root:

```bash
cc -O2 -o draw host/draw.c -lm
```

```bash
./draw
```

That draws 8 sprites of every character to `sprites.png`: 128 sprites took about 4 seconds
on an M3 MacBook, and will take longer on older or slower computers.
`./draw knight -n 12 -t 0.8 -s 7 -o knights.png` draws 12 knights at temperature 0.8 with
seed 7.

### On an M5Stack CoreS3 (screen and touch)

Needs [PlatformIO](https://platformio.org). From `firmware/`:

```bash
pio run -e m5stack-cores3 -t upload_model
```

```bash
pio run -e m5stack-cores3 -t upload
```

The model goes into flash at 0x790000, 6 MB into the `model` partition in
`partitions.csv`, so it can share that partition with other models. Over serial
(115200), type a character name (`knight`) to draw one and print its pixels;
`tools/screenshot.py` saves the screen.

### On any ESP32-S3 board with PSRAM (no screen)

The `esp32s3-headless` build is for ESP32-S3 boards with 8 MB of flash and PSRAM, such as
an ESP32-S3-DevKitC-1 N8R8 (for quad PSRAM boards, set `memory_type` to `qio_qspi` in
`platformio.ini`). PSRAM holds the model's working memory: the attention cache alone is
1.3 MB, more than the chip's internal RAM.

```bash
pio run -e esp32s3-headless -t upload_model
```

```bash
pio run -e esp32s3-headless -t upload
```

Then type a character name over serial, or let `tools/serial_sprites.py` (needs
`pyserial`) ask for some and save them as a PNG:

```bash
python3 tools/serial_sprites.py /dev/ttyUSB0 out.png knight ghost frog
```

About 19 seconds a sprite on a CoreS3 running this build; other ESP32-S3 boards at 240 MHz
should be similar, but PSRAM speed varies between boards.

## Train it yourself

1. Clone [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai) at commit `52ebcbb`, set up
   its environment, and apply `training/esp32-ai.patch` (four small training options:
   another data folder, windows that start at each sprite, starting from saved weights,
   and CPU training):

   ```bash
   git apply /path/to/esp32-sprite-maker/training/esp32-ai.patch
   ```

2. Point `ESP32AI` at that checkout (default `~/esp32-ai`), then build the training data.
   This downloads the Pixel Art Atlas (259 MB) and writes both training files:

   ```bash
   training/prepare_data.sh
   ```

3. Train both stages and export the model into `firmware/model` (about 40 minutes on an
   M3 MacBook):

   ```bash
   training/train.sh
   ```

## Licences and credits

- **Code:** MIT (`LICENSE`). `firmware/src/llm.h` is from
  [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai), MIT (`LICENSE-esp32-ai`).
- **Model:** CC BY-NC 4.0 (`MODEL_LICENSE`). It is trained on the Pixel Art Atlas by
  Angais, released under CC0, whose sprites were made with Krea 2; Krea claims no
  ownership of outputs, but its commercial-use terms apply to them, so the model is for
  non-commercial use.
