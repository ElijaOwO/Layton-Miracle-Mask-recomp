/* Decoding and resampling of the DSP HLE sources.
 *
 * Pure functions without guest memory, so that they can be verified in
 * tests/audio_test.py independently of the runtime. Semantics follow Azahar
 * audio_core/codec.cpp and audio_core/interpolate.cpp. */
#ifndef AUDIO_CODEC_H
#define AUDIO_CODEC_H

#include <stdint.h>

#define AUDIO_CODEC_FRAME_SAMPLES 160
#define AUDIO_INTERP_SCALE (1u << 24)
#define AUDIO_INTERP_MASK  (AUDIO_INTERP_SCALE - 1u)

/* Two historical samples and the fraction of the current position
 * (24 fractional bits, Azahar AudioInterp::State). */
typedef struct {
    int16_t xn1[2];
    int16_t xn2[2];
    uint64_t fposition;
} AudioInterpState;

/* GC-ADPCM (4 bit, 8-byte frames with 14 samples). coeff are 16 s16 values with
 * 11 fractional bits; yn1/yn2 are updated. out receives
 * sample_count (rounded up to even) stereo samples (both channels
 * identical, since ADPCM is mono). Return value: number of samples written. */
uint32_t audio_adpcm_decode(const uint8_t *data, uint32_t sample_count,
                            const int16_t coeff[16], int16_t *yn1, int16_t *yn2,
                            int16_t (*out)[2], uint32_t out_capacity);

/* PCM8: u8 -> s16 (value << 8), mono or stereo. */
uint32_t audio_pcm8_decode(const uint8_t *data, uint32_t sample_count, int stereo,
                           int16_t (*out)[2], uint32_t out_capacity);

/* PCM16 little-endian, mono or stereo. */
uint32_t audio_pcm16_decode(const uint8_t *data, uint32_t sample_count, int stereo,
                            int16_t (*out)[2], uint32_t out_capacity);

/* Resampling: consumes at most *in_len samples starting at *in, writes starting at
 * *outi into out (capacity out_capacity) and returns the number of
 * consumed input samples. in/in_len are advanced accordingly.
 * rate > 1 decimates, rate < 1 interpolates upward. */
uint32_t audio_interp_none(AudioInterpState *st, const int16_t (*in)[2],
                           uint32_t *in_len, float rate, int16_t (*out)[2],
                           uint32_t out_capacity, uint32_t *outi);
uint32_t audio_interp_linear(AudioInterpState *st, const int16_t (*in)[2],
                             uint32_t *in_len, float rate, int16_t (*out)[2],
                             uint32_t out_capacity, uint32_t *outi);

#endif
