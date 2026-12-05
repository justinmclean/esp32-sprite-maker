// Sprite Maker without a screen: for any ESP32-S3 board with PSRAM. Type a character name
// over serial (115200) and it draws a sprite and prints it as 16 rows of palette indices;
// tools/serial_sprites.py turns those into a PNG. Same model, same code as the CoreS3 app.

#include <Arduino.h>
#include "esp_partition.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_random.h"

#define LLM_INT8_ACT 1
#include "llm_s3.h"     // the ESP32-S3 vector kernels; before llm.h
#include "llm.h"
#include "sprites.h"

#ifndef MODEL_OFFSET
#define MODEL_OFFSET 0   // where the model starts inside the "model" partition
#endif
static const float TEMPERATURE = 0.8f;

static Model model;
static Scratch s;

static void *ps(size_t n) {   // PSRAM when there is some, else internal RAM
  void *p = heap_caps_malloc(n, MALLOC_CAP_SPIRAM);
  return p ? p : malloc(n);
}

static bool load() {
  const esp_partition_t *part = esp_partition_find_first(
      ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
  if (!part) { Serial.println("no \"model\" partition: check the partition table"); return false; }
  const void *base;
  esp_partition_mmap_handle_t h;
  if (esp_partition_mmap(part, MODEL_OFFSET, part->size - MODEL_OFFSET, ESP_PARTITION_MMAP_DATA, &base, &h) != ESP_OK ||
      llm_load((const uint8_t *)base, &model) || model.out_vocab != SPRITE_VOCAB) {
    Serial.println("no sprite model: pio run -e <this env> -t upload_model");
    return false;
  }
  Cfg *c = &model.c;
  int D = c->dim, L = c->n_layers, P = c->ple_dim, F = c->ffn, S = c->seq_len;
  s.x = (float *)ps(D * 4); s.h = (float *)ps((F > D ? F : D) * 4); s.qkv = (float *)ps(3 * D * 4);
  s.att = (float *)ps(D * 4); s.g1 = (float *)ps(F * 4); s.g2 = (float *)ps((P > F ? P : F) * 4);
  s.ple = (float *)ps(L * P * 4); s.tmpP = (float *)ps(L * P * 4); s.trow = (float *)ps(L * P * 4);
  s.scores = (float *)ps(S * 4); s.logits = (float *)ps(model.out_vocab * 4);
  // The attention cache in 8-bit keys and 16-bit values (LLM_KV_QUANT), in place of floats.
  void *kv = ps(llm_kv_main_bytes(&model)), *keys = ps(llm_kv_key_bytes(&model));
  void *hot = heap_caps_malloc(llm_kv_hot_bytes(&model), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!kv || !keys || !hot || !s.logits) { Serial.println("not enough memory: this needs an ESP32-S3 with PSRAM"); return false; }
  llm_kv_quant_bind(&model, &s, kv, keys, hot);
  // The S3's vector instructions on both cores, with weights in internal RAM down to 48 KB free.
  size_t free_sram = heap_caps_get_free_size(MALLOC_CAP_INTERNAL), keep = 48 * 1024;
  int n = llm_s3_init(&model, NULL, 1, free_sram > keep ? free_sram - keep : 0);
  Serial.printf("sprite model loaded: %d layers, width %d, llm_s3_init %d, %u KB of weights in internal RAM\n",
                L, D, n, (unsigned)(llm_s3_sram_used / 1024));
  return true;
}

static int sample(const float *logits) {
  float pr[N_PIX_TOKENS], mx = logits[0], sum = 0.f;
  for (int v = 1; v < N_PIX_TOKENS; v++) if (logits[v] > mx) mx = logits[v];
  for (int v = 0; v < N_PIX_TOKENS; v++) { pr[v] = expf((logits[v] - mx) / TEMPERATURE); sum += pr[v]; }
  float r = (esp_random() / 4294967296.0f) * sum;
  for (int v = 0; v < N_PIX_TOKENS; v++) { r -= pr[v]; if (r <= 0.f) return v; }
  return N_PIX_TOKENS - 1;
}

static void draw(int c) {
  static uint8_t sprite[SPRITE_W * SPRITE_H];
  int64_t t0 = esp_timer_get_time();
  llm_forward(&model, CHAR_TOKEN[c], 0, &s);
  for (int i = 0; i < SPRITE_W * SPRITE_H; i++) {
    sprite[i] = sample(s.logits);
    if (i + 1 < SPRITE_W * SPRITE_H) llm_forward(&model, sprite[i], i + 1, &s);
  }
  float secs = (esp_timer_get_time() - t0) / 1e6f;
  Serial.printf("\n>>> %s\n", CHAR_LABEL[c]);
  for (int r = 0; r < SPRITE_H; r++) {
    for (int x = 0; x < SPRITE_W; x++) Serial.printf("%2d ", sprite[r * SPRITE_W + x]);
    Serial.println();
  }
  Serial.printf("--- done: 256 pixels in %.1f s, %.1f pixels/s ---\n", secs, 256 / secs);
}

static bool ready = false;

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\n=== Sprite Maker (no screen) ===");
  ready = load();
  if (ready) {
    Serial.print("type a character:");
    for (int i = 0; i < N_CHARS; i++) Serial.printf(" %s", CHAR_LABEL[i]);
    Serial.println();
  }
}

void loop() {
  static char line[32];
  static int len = 0;
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch != '\r' && ch != '\n') { if (len < 31) line[len++] = ch; continue; }
    if (!len) continue;
    line[len] = 0;
    len = 0;
    if (!ready) { Serial.println("not ready: see the messages above"); continue; }
    bool found = false;
    for (int i = 0; i < N_CHARS; i++)
      if (!strcasecmp(line, CHAR_LABEL[i])) { draw(i); found = true; }
    if (!found) Serial.println("unknown character");
  }
  delay(5);
}
