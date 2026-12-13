/* Host audio output via Windows waveOut (runtime/audio/host_output.c).
 * The output is optional: without an audio device or on errors it stays silent,
 * while the DSP/guest state keeps running unchanged. */
#ifndef AUDIO_HOST_OUTPUT_H
#define AUDIO_HOST_OUTPUT_H

#include <stdint.h>

/* Opens the device on the first push (stereo, 16 bit, AUDIO_DSP_SAMPLE_RATE).
 * Returns 0 if the output is not available. */
int host_audio_open(void);
void host_audio_push(const int16_t *stereo, unsigned frames);
void host_audio_close(void);
void host_audio_set_enabled(int enabled);
/* Host output volume 0..100 % (linear sample scaling, default 100). Affects only
 * what goes to the sound card, never the DSP/guest state or HLE_AUDIO_WAV. */
void host_audio_set_volume(int percent);
int host_audio_get_volume(void);
unsigned host_audio_dropped(void);
unsigned host_audio_underruns(void);

#endif
