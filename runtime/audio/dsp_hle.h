/* HLE DSP audio (Azahar audio_core/hle): 24 sources, mixer and the two
 * DSP RAM regions the game is notified about via pipe 2 (audio).
 *
 * The game writes its configuration into the region with the higher
 * frame counter (counted on the application side); the DSP processes it and
 * writes source/mixer status into the other region. Each audio frame
 * (160 samples @ 32728 Hz, 160*4096*2 ARM11 cycles = 4.889 ms) signals
 * InterruptType::Pipe for DspPipe::Audio.
 *
 * The module API is deliberately narrow: the connection to the dsp::DSP service
 * (pipe buffers, interrupt events, guest memory, guest lock) remains in
 * runtime/kernel/hle.c. */
#ifndef AUDIO_DSP_HLE_H
#define AUDIO_DSP_HLE_H

#include <stdint.h>

#define AUDIO_DSP_REGION0_ADDR 0x1FF50000u
#define AUDIO_DSP_REGION1_ADDR 0x1FF70000u
#define AUDIO_DSP_REGION_SIZE  0x8000u
/* DSP RAM: 0x1FF00000, 0x80000 bytes (Azahar DspMemory::raw_memory). */
#define AUDIO_DSP_RAM_ADDR     0x1FF00000u
#define AUDIO_DSP_RAM_SIZE     0x80000u

/* Physical guest address -> virtual guest address in the port memory.
 * The port maps guest memory via virtual addresses; FCRAM
 * (phys 0x20000000+x) appears in the process as linear heap 0x14000000+x
 * (3DS memory map, same mapping as gpu_pica_phys_to_guest).
 * Previously only x was masked -> samples came from the code area.
 * DSP RAM (0x1FF00000) is mapped virtually identically. */
#define AUDIO_FCRAM_PADDR  0x20000000u
#define AUDIO_FCRAM_SIZE   0x08000000u
#define AUDIO_LINEAR_VADDR 0x14000000u
static inline uint32_t audio_phys_to_guest(uint32_t phys) {
    if (phys >= AUDIO_FCRAM_PADDR && phys - AUDIO_FCRAM_PADDR < AUDIO_FCRAM_SIZE)
        return AUDIO_LINEAR_VADDR + (phys - AUDIO_FCRAM_PADDR);
    return phys;
}
/* Like Azahar source.cpp: DSP DMA ignores the lower two address bits
 * (GetPhysicalPointer(addr & 0xFFFFFFFC)). */
static inline uint32_t audio_phys_to_guest_aligned(uint32_t phys) {
    return audio_phys_to_guest(phys & 0xFFFFFFFCu);
}

#define AUDIO_DSP_NUM_SOURCES  24
#define AUDIO_DSP_SAMPLES_PER_FRAME 160
#define AUDIO_DSP_SAMPLE_RATE  32728

/* 160 samples * 4096 Teaklite cycles * 2 ARM11 cycles (Azahar hle.cpp). */
#define AUDIO_DSP_FRAME_TICKS  1310720u

/* status: 0 = Off, 1 = On, 2 = Sleeping (Azahar DspState). */
enum {
    AUDIO_DSP_OFF = 0,
    AUDIO_DSP_ON = 1,
    AUDIO_DSP_SLEEPING = 2
};

/* Interrupt types as in Service::DSP::InterruptType. */
enum {
    AUDIO_DSP_INT_ZERO = 0,
    AUDIO_DSP_INT_DMA = 1,
    AUDIO_DSP_INT_PIPE = 2
};

/* Memory + guest lock. mem is the guest memory; mem_size limits the
 * regions. One frame (read configuration, clear dirty bits, write the status
 * of all sources) must run atomically with respect to the guest (hang 2:
 * otherwise the sound thread read source 0 from frame N and source 1 from N+1). In the port
 * the guest scheduler runs it (timing model, audio_dsp_set_notify);
 * without notify it runs together with its notification under the guest lock (enter/leave).
 * try_enter: non-blocking attempt, 1 = lock acquired. */
void audio_dsp_init(uint8_t *mem, uint32_t mem_size);
void audio_dsp_set_lock(void (*enter)(void), void (*leave)(void));
/* Timing model: the audio thread only counts due frames and calls
 * notify(); the guest scheduler runs them between guest blocks via
 * audio_dsp_run_due() (atomically with the guest, like Azahar's core_timing tick).
 * audio_dsp_due(): 1 = a frame is pending. run_due returns 1 as long as
 * frames are still pending (e.g. because the next one waits for the game's response). */
void audio_dsp_set_notify(void (*notify)(void));
int audio_dsp_due(void);
int audio_dsp_run_due(void);
unsigned long long audio_dsp_late_frames(void);
unsigned long long audio_dsp_waited_frames(void);
unsigned long long audio_dsp_dropped_due(void);
void audio_dsp_set_trylock(int (*try_enter)(void));
/* Deterministic mode (runtime/kernel/vclock.h): set the time source for
 * coupling to the game response (after audio_dsp_init, before
 * audio_dsp_start). Then no timing thread starts; the scheduler reports
 * each due frame with audio_dsp_add_due(). defer_until_ns: end of a
 * currently running wait for the game response (0 = none). */
void audio_dsp_set_clock(uint64_t (*now_ns)(void));
void audio_dsp_add_due(void);
uint64_t audio_dsp_defer_until_ns(void);

/* Deliver queued DSP messages (interrupts, struct addresses).
 * The caller MUST hold the guest lock. Cheap if nothing is pending. */
void audio_dsp_flush_events(void);
long long audio_dsp_last_flush_delay_us(void);   /* diagnostics */

/* Interrupt callback: called from the audio thread and signals the
 * guest event bound via RegisterInterruptEvents (hle.c). */
void audio_dsp_set_interrupt(void (*handler)(int type, int pipe));

/* Callback that writes the 15 DSP struct addresses into the audio pipe and
 * signals InterruptType::Pipe/Audio (hle.c: dsp_audio_struct_addresses).
 * Called on Initialize, Wakeup and when Sleep completes, as in
 * Azahar AudioPipeWriteStructAddresses. */
void audio_dsp_set_struct_addresses(void (*handler)(void));

/* Host output (runtime/audio/host_output.c). May fail; the
 * guest state continues to run independently of it. */
void audio_dsp_set_host_output(int enabled);

/* Write pipe 2 (audio): Azahar PipeWrite. buffer[0] is the
 * StateChange value (0 Initialize, 1 Shutdown, 2 Wakeup, 3 Sleep); further
 * bytes are ignored as on hardware. */
void audio_dsp_pipe_write(const uint8_t *buffer, uint32_t size);

/* dsp::DSP RecvData(0)/RecvDataIsReady(0) (Azahar DspHle::Impl). */
uint16_t audio_dsp_recv_data(void);
int audio_dsp_recv_data_ready(void);

/* Start/stop the thread (hle_init / hle_report). */
void audio_dsp_start(void);
void audio_dsp_stop(void);

/* One audio frame (160 samples). The audio thread calls this periodically; tests
 * use it to drive frame processing deterministically. The guest lock is
 * taken during this if it is set. */
void audio_dsp_tick(void);

/* Diagnostic counter: generated frames. */
unsigned long long audio_dsp_frames(void);

#endif
