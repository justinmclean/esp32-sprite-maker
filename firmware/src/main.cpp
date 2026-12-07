// Sprite Maker: pick a character on the touchscreen and a small model (717,000
// parameters, trained on 1.4M CC0 sprites from the Pixel Art Atlas) draws a new
// 16 x 16 sprite of it, one pixel at a time, on the CoreS3-SE.
//
// The inference code (llm.h, llm_s3.h, llm_s3_dot.S) comes from justinmclean/esp32-ai, a
// fork of slvDev/esp32-ai (MIT). The UI is based on
// Recipe Maker.
//
// The model sits 0x6F0000 into the "model" partition, after the recipe, bard and cocktail
// models, so they all stay on the device and switching apps only needs the app flashed.

#include <M5Unified.h>
#include "esp_partition.h"
#include "model_dir.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_random.h"

#define LLM_INT8_ACT 1
#include "llm_s3.h"     // the ESP32-S3 vector kernels; before llm.h
#include "llm.h"
#include "sprites.h"

// ---- tunables --------------------------------------------------------------
static const float TEMPERATURE = 0.8f;      // 1.0 gives speckled, broken shapes
static const size_t MODEL_OFFSET = 0x6F0000; // within the "model" partition (packed layout)
static const int SCALE = 12;                 // 16 x 12 = 192 px sprite
static const uint16_t BG = 0x2945;           // dark slate behind transparent pixels
// Internal RAM left for the app after the fastest weights move there from PSRAM.
static const size_t SRAM_RESERVE = 48 * 1024;

// ---- model state -----------------------------------------------------------
static Model model;
static Scratch s;

static void *ps(size_t n) { return heap_caps_malloc(n, MALLOC_CAP_SPIRAM); }
static void fatal(const char *msg) {
  Serial.printf("FATAL: %s\n", msg);
  M5.Display.fillScreen(TFT_BLACK);
  M5.Display.setTextColor(TFT_RED, TFT_BLACK);
  M5.Display.setTextDatum(top_left);
  M5.Display.setFont(&fonts::Font0);
  M5.Display.setTextSize(2);
  M5.Display.setCursor(4, 40);
  M5.Display.printf("FATAL: %s", msg);
  while (1) delay(1000);
}
static void *ps_or_die(size_t n, const char *what) {
  void *p = ps(n);
  if (!p) fatal(what);
  return p;
}
static void *sram_or_die(size_t n, const char *what) {
  void *p = heap_caps_malloc(n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!p) fatal(what);
  return p;
}

static void alloc_scratch() {
  Cfg *c = &model.c;
  int D = c->dim, L = c->n_layers, P = c->ple_dim, F = c->ffn, S = c->seq_len;
  s.x      = (float *)sram_or_die(D * 4, "x");
  s.h      = (float *)sram_or_die((F > D ? F : D) * 4, "h");
  s.qkv    = (float *)sram_or_die(3 * D * 4, "qkv");
  s.att    = (float *)sram_or_die(D * 4, "att");
  s.g1     = (float *)sram_or_die(F * 4, "g1");
  s.g2     = (float *)sram_or_die((P > F ? P : F) * 4, "g2");
  s.ple    = (float *)sram_or_die(L * P * 4, "ple");
  s.tmpP   = (float *)sram_or_die(L * P * 4, "tmpP");
  s.trow   = (float *)sram_or_die(L * P * 4, "trow");
  s.scores = (float *)sram_or_die(S * 4, "scores");
  s.logits = (float *)ps_or_die((size_t)model.out_vocab * 4, "logits");
  // The attention cache in 8-bit keys and 16-bit values (LLM_KV_QUANT), in place of floats.
  llm_kv_quant_bind(&model, &s, ps_or_die(llm_kv_main_bytes(&model), "kv cache"),
                    ps_or_die(llm_kv_key_bytes(&model), "kv keys"),
                    sram_or_die(llm_kv_hot_bytes(&model), "kv temporaries"));
}

static void load_model() {
  const esp_partition_t *part = esp_partition_find_first(
      ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
  if (!part) fatal("model partition not found");
  size_t off = model_dir_find(part, "sprite", MODEL_OFFSET);   // the lookup table, else MODEL_OFFSET
  if (part->size <= off) fatal("model partition too small");
  const void *base;
  esp_partition_mmap_handle_t h;
  if (esp_partition_mmap(part, off, part->size - off,
                         ESP_PARTITION_MMAP_DATA, &base, &h) != ESP_OK)
    fatal("mmap failed");
  if (llm_load((const uint8_t *)base, &model))
    fatal("no sprite model: pio run -t upload_model");
  if (model.out_vocab != SPRITE_VOCAB) fatal("not the sprite model: pio run -t upload_model");
  alloc_scratch();
  // The S3's vector instructions on both cores, with as many weights in internal RAM as
  // leaves SRAM_RESERVE. If this fails, the portable code still runs, more slowly.
  size_t free_sram = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  int n = llm_s3_init(&model, NULL, 1, free_sram > SRAM_RESERVE ? free_sram - SRAM_RESERVE : 0);
  Serial.printf("model loaded: D=%d L=%d vocab=%d, PSRAM used %.2f MB, llm_s3_init %d, "
                "%u KB of weights in internal RAM, %u KB internal RAM free\n",
                model.c.dim, model.c.n_layers, model.out_vocab,
                (heap_caps_get_total_size(MALLOC_CAP_SPIRAM) - heap_caps_get_free_size(MALLOC_CAP_SPIRAM)) / 1048576.0, n,
                (unsigned)(llm_s3_sram_used / 1024),
                (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
}

// ---- display basics --------------------------------------------------------
static const int BAR_H = 24;
static int screenW, screenH;

static void drawBar(const char *msg, uint16_t bg = TFT_NAVY, const char *right = "") {
  M5.Display.fillRect(0, 0, screenW, BAR_H, bg);
  M5.Display.setTextColor(TFT_WHITE, bg);
  M5.Display.setTextSize(1);
  M5.Display.setFont(&fonts::FreeSansBold9pt7b);
  M5.Display.setTextDatum(middle_left);
  M5.Display.drawString(msg, 6, BAR_H / 2);
  M5.Display.setTextDatum(middle_right);
  M5.Display.drawString(right, screenW - 6, BAR_H / 2);
}

static void drawButton(int x, int y, int w, int h, const char *label, uint16_t fill, uint16_t text,
                       const lgfx::IFont *only = nullptr) {
  M5.Display.fillRoundRect(x, y, w, h, 8, fill);
  M5.Display.setTextColor(text, fill);
  M5.Display.setTextDatum(middle_center);
  M5.Display.setTextSize(1);
  static const lgfx::IFont *SIZES[] = { &fonts::FreeSansBold12pt7b, &fonts::FreeSansBold9pt7b, &fonts::Font2 };
  for (auto f : SIZES) {
    M5.Display.setFont(only ? only : f);
    if (only || M5.Display.textWidth(label) <= w - 10) break;
  }
  M5.Display.drawString(label, x + w / 2, y + h / 2);
}

// ---- character picker: 4 columns, as many rows as the characters need -------------
static void cellRect(int i, int &x, int &y, int &w, int &h) {
  const int pad = 5, cols = 4, rows = (N_CHARS + cols - 1) / cols;
  w = (screenW - pad * (cols + 1)) / cols;
  h = (screenH - BAR_H - pad * (rows + 1)) / rows;
  x = pad + (i % cols) * (w + pad);
  y = BAR_H + pad + (i / cols) * (h + pad);
}

static int hitCell(int tx, int ty) {
  for (int i = 0; i < N_CHARS; i++) {
    int x, y, w, h;
    cellRect(i, x, y, w, h);
    if (tx >= x && tx < x + w && ty >= y && ty < y + h) return i;
  }
  return -1;
}

static void drawPicker() {
  M5.Display.fillScreen(TFT_BLACK);
  drawBar("Pick a character");
  for (int i = 0; i < N_CHARS; i++) {
    int x, y, w, h;
    cellRect(i, x, y, w, h);
    drawButton(x, y, w, h, CHAR_LABEL[i], TFT_DARKCYAN, TFT_WHITE, &fonts::Font2);   // one size for all
  }
}

// ---- sprite view -------------------------------------------------------------------
// Laid out from the real screen size. On a tall screen (the CoreS3 is 240 x 320 in this
// rotation) the sprite is centred at the top with Again and New side by side below it;
// on a wide one the buttons stand to the right of the sprite.
struct Box { int x, y, w, h; bool hit(int tx, int ty) const { return tx >= x && tx < x + w && ty >= y && ty < y + h; } };
static const int SPR_SIZE = SPRITE_W * SCALE, BTN_H = 56, GAP = 12;
static bool tall() { return screenH - BAR_H >= SPR_SIZE + BTN_H + 3 * GAP; }
static int sprX() { return tall() ? (screenW - SPR_SIZE) / 2 : GAP; }
static int sprY() {
  if (tall()) return BAR_H + (screenH - BAR_H - SPR_SIZE - BTN_H - GAP) / 3;
  return BAR_H + (screenH - BAR_H - SPR_SIZE) / 2;
}
static Box doneButton(int i) {   // 0 Again, 1 New
  if (tall()) {
    int y = sprY() + SPR_SIZE + GAP + (screenH - (sprY() + SPR_SIZE + GAP) - BTN_H) / 2;
    int w = (screenW - 3 * GAP) / 2;
    return {GAP + i * (w + GAP), y, w, BTN_H};
  }
  int x = sprX() + SPR_SIZE + GAP, w = screenW - x - GAP;
  int y = BAR_H + (screenH - BAR_H - 2 * BTN_H - GAP) / 2;
  return {x, y + i * (BTN_H + GAP), w, BTN_H};
}

static void drawPixel(int i, int tok) {
  int x = sprX() + (i % SPRITE_W) * SCALE, y = sprY() + (i / SPRITE_W) * SCALE;
  M5.Display.fillRect(x, y, SCALE, SCALE, tok == 0 ? BG : PALETTE565[tok]);
}

static void drawSpriteView() {
  M5.Display.fillRect(0, BAR_H, screenW, screenH - BAR_H, TFT_BLACK);
  M5.Display.fillRect(sprX(), sprY(), SPR_SIZE, SPR_SIZE, BG);
}

static void drawDoneButtons() {
  Box a = doneButton(0), n = doneButton(1);
  drawButton(a.x, a.y, a.w, a.h, "Again", TFT_MAROON, TFT_WHITE);
  drawButton(n.x, n.y, n.w, n.h, "New", TFT_DARKGREEN, TFT_WHITE);
}

static int hitDoneButton(int tx, int ty) {
  for (int i = 0; i < 2; i++) if (doneButton(i).hit(tx, ty)) return i;
  return -1;
}

// ---- sampling: pixel tokens only -------------------------------------------------
static int sample(const float *logits) {
  float pr[N_PIX_TOKENS], mx = logits[0], sum = 0.f;
  for (int v = 1; v < N_PIX_TOKENS; v++) if (logits[v] > mx) mx = logits[v];
  for (int v = 0; v < N_PIX_TOKENS; v++) { pr[v] = expf((logits[v] - mx) / TEMPERATURE); sum += pr[v]; }
  float r = (esp_random() / 4294967296.0f) * sum;
  for (int v = 0; v < N_PIX_TOKENS; v++) { r -= pr[v]; if (r <= 0.f) return v; }
  return N_PIX_TOKENS - 1;
}

// ---- app state machine -----------------------------------------------------
enum State { PICK, DRAWING, DONE };
static State state = PICK;
static int pick = 0, pix = 0;
static uint8_t sprite[SPRITE_W * SPRITE_H];
static int64_t t_start = 0;

static void showPicker() { state = PICK; drawPicker(); }

static void startSprite(int c) {
  pick = c; pix = 0;
  drawBar(CHAR_LABEL[c]);
  drawSpriteView();
  llm_forward(&model, CHAR_TOKEN[c], 0, &s);
  t_start = esp_timer_get_time();
  state = DRAWING;
}

static void finishSprite() {
  float secs = (esp_timer_get_time() - t_start) / 1e6f;
  // Serial: one line per row of palette indices, for checking on a computer.
  Serial.printf("\n>>> %s\n", CHAR_LABEL[pick]);
  for (int r = 0; r < SPRITE_H; r++) {
    for (int c = 0; c < SPRITE_W; c++) Serial.printf("%2d ", sprite[r * SPRITE_W + c]);
    Serial.println();
  }
  Serial.printf("--- done: %d pixels in %.1f s, %.1f pixels/s ---\n", pix, secs, pix / secs);
  char buf[24];
  snprintf(buf, sizeof buf, "%.1f s", secs);
  char right[32];
  snprintf(right, sizeof right, "AI, %s", buf);
  drawBar(CHAR_LABEL[pick], TFT_DARKGREY, right);
  drawDoneButtons();
  state = DONE;
}

static void stepSprite() {
  int tok = sample(s.logits);
  sprite[pix] = tok;
  drawPixel(pix, tok);
  pix++;
  if (pix == SPRITE_W * SPRITE_H) { finishSprite(); return; }
  llm_forward(&model, tok, pix, &s);
}

// ---- serial: "knight", "again", "new" ---------------------------------------------
static bool readSerialLine(char *buf, int cap) {
  static int len = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r' || c == '\n') {
      if (len == 0) continue;
      buf[len] = 0; len = 0;
      return true;
    }
    if (len < cap - 1) buf[len++] = c;
  }
  return false;
}

// "shot": send the screen as raw RGB565 rows, for checking the layout on a computer.
static void screenshot() {
  static uint16_t row[320];
  Serial.printf("SHOT %d %d\n", screenW, screenH);
  for (int y = 0; y < screenH; y++) {
    M5.Display.readRect(0, y, screenW, 1, row);
    Serial.write((const uint8_t *)row, screenW * 2);
  }
  Serial.flush();
}

static void serialCommand(const char *line) {
  if (!strcasecmp(line, "shot")) { screenshot(); return; }
  if (!strcasecmp(line, "again")) { if (state == DONE) startSprite(pick); return; }
  if (!strcasecmp(line, "new")) { showPicker(); return; }
  for (int i = 0; i < N_CHARS; i++)
    if (!strcasecmp(line, CHAR_LABEL[i])) { startSprite(i); return; }
  Serial.println("type a character, e.g. knight");
}

// ---- setup / loop ------------------------------------------------------------
void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  Serial.begin(115200);
  M5.Display.setRotation(1);
  screenW = M5.Display.width();
  screenH = M5.Display.height();
  M5.Display.fillScreen(TFT_BLACK);
  drawBar("loading model...");
  Serial.println("\n=== Sprite Maker ===");
  load_model();
  Serial.println("ready: tap a character, or type e.g. \"knight\"");
  showPicker();
}

void loop() {
  M5.update();
  auto t = M5.Touch.getDetail();

  static char line[32];
  if (readSerialLine(line, sizeof line)) { serialCommand(line); return; }

  switch (state) {
    case PICK:
      if (t.wasClicked()) {
        int b = hitCell(t.x, t.y);
        if (b >= 0) startSprite(b);
      }
      break;
    case DRAWING:
      stepSprite();
      break;
    case DONE:
      if (t.wasClicked()) {
        int b = hitDoneButton(t.x, t.y);
        if (b == 0) startSprite(pick);
        else if (b == 1) showPicker();
      }
      break;
  }
  if (state != DRAWING) delay(10);
}
