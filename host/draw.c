/* Draw sprites on a computer with the same model file and the same inference code as the
 * device (firmware/src/llm.h, int8 activations as on the ESP32-S3), and save them as a PNG.
 * No Python or PyTorch: one C file and a C compiler.
 *
 *   cc -O2 -o draw host/draw.c -lm
 *   ./draw                         every character, 8 sprites each, to sprites.png
 *   ./draw knight -n 12 -t 0.8 -s 7 -o knights.png
 *   ./draw -n 125 -r gen.bin      also write the raw pixel indices (for eval_sprites.py)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

#define LLM_INT8_ACT 1
#define LLM_KV_QUANT 1   // the device's attention cache: 8-bit keys, 16-bit values
#include "../firmware/src/llm.h"
#include "../firmware/src/sprites.h"

static uint64_t rng_state = 88172645463325252ULL;
static double rnd(void) {   /* xorshift64*, uniform in [0, 1) */
  rng_state ^= rng_state >> 12; rng_state ^= rng_state << 25; rng_state ^= rng_state >> 27;
  return (double)((rng_state * 2685821657736338717ULL) >> 11) / 9007199254740992.0;
}

/* Pixel tokens only, as on the device. */
static int sample(const float *logits, float temperature) {
  float mx = logits[0], p[N_PIX_TOKENS], sum = 0;
  for (int v = 1; v < N_PIX_TOKENS; v++) if (logits[v] > mx) mx = logits[v];
  for (int v = 0; v < N_PIX_TOKENS; v++) { p[v] = expf((logits[v] - mx) / temperature); sum += p[v]; }
  double r = rnd() * sum;
  for (int v = 0; v < N_PIX_TOKENS; v++) { r -= p[v]; if (r <= 0) return v; }
  return N_PIX_TOKENS - 1;
}

/* ---- a PNG without zlib: deflate "stored" blocks, CRC-32 and Adler-32 by hand ---------- */
static uint32_t crc_table[256];
static uint32_t crc(const uint8_t *b, size_t n, uint32_t c) {
  if (!crc_table[1])
    for (uint32_t i = 0; i < 256; i++) {
      uint32_t k = i;
      for (int j = 0; j < 8; j++) k = k & 1 ? 0xEDB88320u ^ (k >> 1) : k >> 1;
      crc_table[i] = k;
    }
  c = ~c;
  while (n--) c = crc_table[(c ^ *b++) & 0xFF] ^ (c >> 8);
  return ~c;
}
static void be32(uint8_t *p, uint32_t v) { p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = v; }
static void chunk(FILE *f, const char *type, const uint8_t *data, uint32_t n) {
  uint8_t h[8];
  be32(h, n); memcpy(h + 4, type, 4);
  fwrite(h, 1, 8, f);
  fwrite(data, 1, n, f);
  uint32_t c = crc((const uint8_t *)type, 4, 0);
  c = crc(data, n, c);
  be32(h, c);
  fwrite(h, 1, 4, f);
}
static int write_png(const char *path, const uint8_t *rgb, int w, int h) {
  size_t raw_n = (size_t)h * (1 + 3 * w), blocks = (raw_n + 65534) / 65535;
  uint8_t *raw = malloc(raw_n), *z = malloc(raw_n + blocks * 5 + 6);
  for (int y = 0; y < h; y++) { raw[y * (1 + 3 * w)] = 0; memcpy(raw + y * (1 + 3 * w) + 1, rgb + (size_t)y * 3 * w, 3 * w); }
  size_t o = 0, a = 1, b = 0;
  z[o++] = 0x78; z[o++] = 0x01;
  for (size_t i = 0; i < raw_n; i += 65535) {
    size_t n = raw_n - i < 65535 ? raw_n - i : 65535;
    z[o++] = i + n == raw_n;
    z[o++] = n & 0xFF; z[o++] = n >> 8; z[o++] = ~n & 0xFF; z[o++] = (~n >> 8) & 0xFF;
    memcpy(z + o, raw + i, n); o += n;
  }
  for (size_t i = 0; i < raw_n; i++) { a = (a + raw[i]) % 65521; b = (b + a) % 65521; }
  be32(z + o, (uint32_t)(b << 16 | a)); o += 4;
  FILE *f = fopen(path, "wb");
  if (!f) return 1;
  fwrite("\x89PNG\r\n\x1a\n", 1, 8, f);
  uint8_t ihdr[13];
  be32(ihdr, w); be32(ihdr + 4, h);
  ihdr[8] = 8; ihdr[9] = 2; ihdr[10] = ihdr[11] = ihdr[12] = 0;
  chunk(f, "IHDR", ihdr, 13);
  chunk(f, "IDAT", z, (uint32_t)o);
  chunk(f, "IEND", NULL, 0);
  fclose(f);
  free(raw); free(z);
  return 0;
}

int main(int argc, char **argv) {
  const char *model_path = "firmware/model/model.bin", *out = "sprites.png", *only = NULL, *raw = NULL;
  int per = 8;
  float temperature = 0.8f;
  rng_state ^= (uint64_t)time(NULL) * 0x9E3779B97F4A7C15ULL;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-n") && i + 1 < argc) per = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-t") && i + 1 < argc) temperature = atof(argv[++i]);
    else if (!strcmp(argv[i], "-s") && i + 1 < argc) rng_state = strtoull(argv[++i], NULL, 10) * 0x9E3779B97F4A7C15ULL + 1;
    else if (!strcmp(argv[i], "-o") && i + 1 < argc) out = argv[++i];
    else if (!strcmp(argv[i], "-m") && i + 1 < argc) model_path = argv[++i];
    else if (!strcmp(argv[i], "-r") && i + 1 < argc) raw = argv[++i];
    else only = argv[i];
  }

  FILE *f = fopen(model_path, "rb");
  if (!f) { fprintf(stderr, "can't open %s (run from the repo root, or pass -m)\n", model_path); return 1; }
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  uint8_t *base = malloc(n);
  if (fread(base, 1, n, f) != (size_t)n) return 1;
  fclose(f);
  Model m;
  if (llm_load(base, &m) || m.out_vocab != SPRITE_VOCAB) { fprintf(stderr, "not the sprite model\n"); return 1; }
  /* Stage weights to int8, as the device does, so the arithmetic matches it. */
  llm_stage_core_int8_alloc(&m, malloc);
  void *head = malloc(llm_stage_int8_bytes(&m.out_head));
  llm_stage_int8(&m.out_head, head);
  Cfg *c = &m.c;
  int D = c->dim, L = c->n_layers, P = c->ple_dim, F = c->ffn, S = c->seq_len;
  Scratch s;
  s.x = malloc(D * 4); s.h = malloc((F > D ? F : D) * 4); s.qkv = malloc(3 * D * 4); s.att = malloc(D * 4);
  s.g1 = malloc(F * 4); s.g2 = malloc((P > F ? P : F) * 4); s.ple = malloc(L * P * 4);
  s.tmpP = malloc(L * P * 4); s.trow = malloc(L * P * 4); s.scores = malloc(S * 4);
  s.logits = malloc(m.out_vocab * 4);
  llm_kv_quant_bind(&m, &s, malloc(llm_kv_quant_bytes(&m)), NULL, NULL);

  int chars[N_CHARS], rows = 0;
  for (int i = 0; i < N_CHARS; i++)
    if (!only || !strcasecmp(only, CHAR_LABEL[i])) chars[rows++] = i;
  if (!rows) { fprintf(stderr, "unknown character %s\n", only); return 1; }

  const int scale = 6, cell = SPRITE_W * scale + 2;
  int w = per * cell, h = rows * cell;
  uint8_t *img = malloc((size_t)w * h * 3);
  FILE *rawf = raw ? fopen(raw, "wb") : NULL;   /* per sprite: character index, 256 pixels */
  uint8_t sprite[SPRITE_W * SPRITE_H];
  memset(img, 255, (size_t)w * h * 3);
  clock_t t0 = clock();
  for (int r = 0; r < rows; r++) {
    for (int k = 0; k < per; k++) {
      llm_forward(&m, CHAR_TOKEN[chars[r]], 0, &s);
      for (int i = 0; i < SPRITE_W * SPRITE_H; i++) {
        int tok = sample(s.logits, temperature);
        sprite[i] = (uint8_t)tok;
        uint16_t c565 = PALETTE565[tok];
        uint8_t rgb[3] = {(uint8_t)((c565 >> 11) * 255 / 31), (uint8_t)((c565 >> 5 & 63) * 255 / 63),
                          (uint8_t)((c565 & 31) * 255 / 31)};
        if (tok == 0) { rgb[0] = 40; rgb[1] = 40; rgb[2] = 48; }   /* transparent */
        int px = k * cell + (i % SPRITE_W) * scale, py = r * cell + (i / SPRITE_W) * scale;
        for (int dy = 0; dy < scale; dy++)
          for (int dx = 0; dx < scale; dx++) memcpy(img + ((size_t)(py + dy) * w + px + dx) * 3, rgb, 3);
        if (i + 1 < SPRITE_W * SPRITE_H) llm_forward(&m, tok, i + 1, &s);
      }
      if (rawf) { uint8_t ci = (uint8_t)chars[r]; fwrite(&ci, 1, 1, rawf); fwrite(sprite, 1, sizeof sprite, rawf); }
    }
    printf("%s\n", CHAR_LABEL[chars[r]]);
  }
  printf("%d sprites in %.1f s\n", rows * per, (double)(clock() - t0) / CLOCKS_PER_SEC);
  if (rawf) fclose(rawf);
  if (write_png(out, img, w, h)) { fprintf(stderr, "can't write %s\n", out); return 1; }
  printf("saved %s\n", out);
  return 0;
}
