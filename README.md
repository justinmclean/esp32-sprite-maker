# ESP32 Sprite Maker

A small model on an ESP32-S3 that draws new 16 x 16 pixel-art game characters, one
pixel at a time, on the M5Stack CoreS3. Pick a knight, a slime or a ghost, and watch a
sprite nobody has drawn before appear in about 7 seconds.

![Sprites drawn by the model](docs/sprites.png)

*Rows: knight, wizard, witch, robot, slime, ghost, dragon, skeleton, zombie, goblin,
pirate, ninja, alien, cat, frog.*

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
[slvDev/esp32-ai](https://github.com/slvDev/esp32-ai), which the device and `host/draw.c`
both read. The inference code in `firmware/src` (`llm.h`, `llm_s3.h` and `llm_s3_dot.S`) is
from [justinmclean/esp32-ai](https://github.com/justinmclean/esp32-ai) at commit
`074f6bd`, which adds the ESP32-S3's vector instructions, a quantised attention cache and
the second core: a sprite took 18.4 seconds and now takes 7.1.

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
  run on the ESP32-S3 by the inference code from
  [justinmclean/esp32-ai](https://github.com/justinmclean/esp32-ai), a fork of it.
- **Trained in three stages** on the [Pixel Art Atlas](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m)
  (1.4 million 16 x 16 sprites, CC0):
  1. all 1.4 million sprites, so it learns what makes pixel art look right: outlines,
     shading, solid shapes;
  2. a short fine-tune on the character sprites, so each character token means its
     character. Without it, a "skeleton" came out as a skeleton about 3 times in 8;
  3. 500 steps of quantisation-aware training: each step runs on the weights rounded to
     4 bits as the device holds them, so the model learns weights that still work after
     rounding. That lifted the average score below from 67% to 76%.
- **Cleaned and balanced character sprites:** the atlas's character labels come from
  AI-written captions, and some are wrong (a "goblin" that is a knight in green). A small
  classifier scores each character sprite, out of fold (never on a sprite it trained on),
  and the fifth it can't tell are their character are left out of the fine-tune
  (`training/filter_sprites.py`). The rest are balanced so rare characters (ghosts,
  skeletons) are seen enough: that lifted the average score below from 54% to 67%.
- **15 characters on the picker.** The model also knows "monster", but it is too vague
  (it was what the other characters were most often mistaken for), so the picker leaves
  it out (`HIDDEN` in `training/make_sprites_h.py`).
- **A fixed 32-colour palette**, fitted to the sprites' colours (`training/palette32.npy`).

### How good is it?

Checked on 1,875 sprites (125 of each character) drawn by `host/draw.c` (the device model and arithmetic), with `training/eval_sprites.py`:

- **Copies of training sprites:** none. Not one of 1,875 sprites is an exact or near copy (13 pixels or fewer different) of a training sprite of the same character; the closest typically differs by about 105 of 256 pixels.
- **Does each character look like itself?** Scored by a small classifier trained on all the
  real sprites, unfiltered (87% on held-out real sprites, the ceiling for these scores). It
  is the same kind of classifier as the filter, so the gain over the unfiltered model
  (the first score) flatters the filter a little; the sprites look better by eye too. The
  scores are: fine-tuned on the unfiltered sprites, on the filtered ones, then after the
  quantisation-aware training.

| Character | Looks like itself | Most often mistaken for |
|---|---|---|
| skeleton | 65% → 92% → 89% | knight |
| slime | 96% → 92% → 92% | monster |
| cat | 82% → 88% → 93% | slime |
| ghost | 57% → 81% → 88% | slime |
| witch | 50% → 73% → 77% | wizard |
| ninja | 51% → 66% → 85% | alien |
| pirate | 50% → 66% → 70% | ninja |
| wizard | 35% → 64% → 71% | witch |
| knight | 68% → 62% → 75% | robot |
| dragon | 62% → 61% → 67% | monster |
| frog | 54% → 60% → 82% | monster |
| robot | 58% → 56% → 81% | knight |
| alien | 36% → 54% → 72% | slime |
| zombie | 28% → 44% → 54% | alien |
| goblin | 19% → 38% → 38% | knight |
| **average** | **54% → 67% → 76%** | |

Some mix-ups are between characters that look alike (wizard and witch, pirate and ninja).
Goblins and zombies are still the weakest: expect some misses.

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

That draws 8 sprites of every character to `sprites.png`: 120 sprites took about 4 seconds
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

The model goes into flash at 0x880000, 0x6F0000 into the `model` partition in
`partitions.csv`, so it can share that partition with other models. Over serial
(115200), type a character name (`knight`) to draw one and print its pixels;
`tools/screenshot.py` saves the screen.

### On any ESP32-S3 board with PSRAM (no screen)

The `esp32s3-headless` build is for ESP32-S3 boards with 8 MB of flash and PSRAM, such as
an ESP32-S3-DevKitC-1 N8R8 (for quad PSRAM boards, set `memory_type` to `qio_qspi` in
`platformio.ini`). PSRAM holds the model's working memory: the attention cache alone is
0.5 MB, more than the chip's internal RAM.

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

About 7 seconds a sprite on a CoreS3 running this build; other ESP32-S3 boards at 240 MHz
should be similar, but PSRAM speed varies between boards.

## Train it yourself

1. Clone [justinmclean/esp32-ai](https://github.com/justinmclean/esp32-ai), a fork of
   [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai) with the training options this
   needs (another data folder, windows that start at each sprite, and starting from saved
   weights), check out commit `75bc998`, the one this model was trained with, and set up
   its environment. The same changes are in `training/esp32-ai.patch`, for applying to
   slvDev's commit `52ebcbb` yourself.

   ```bash
   git clone https://github.com/justinmclean/esp32-ai.git ~/esp32-ai
   git -C ~/esp32-ai checkout 75bc998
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

- **Code:** MIT (`LICENSE`). `firmware/src/llm.h`, `llm_s3.h` and `llm_s3_dot.S` are from
  [justinmclean/esp32-ai](https://github.com/justinmclean/esp32-ai), a fork of
  [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai), MIT (`LICENSE-esp32-ai`), with
  vector kernels from [msb-msb/esp32-ai](https://github.com/msb-msb/esp32-ai) (MIT).
- **Model:** CC BY-NC 4.0 (`MODEL_LICENSE`). It is trained on the Pixel Art Atlas by
  Angais, released under CC0, whose sprites were made with Krea 2; Krea claims no
  ownership of outputs, but its commercial-use terms apply to them, so the model is for
  non-commercial use.
