/* Block hook + diagnostics for the recompiled code.
 * Trace format identical to tools/trace/azahar/ctr_trace.cpp: "CTRTRC01" + records. */
#ifndef ARM_TRACE_H
#define ARM_TRACE_H

#include <stdint.h>

struct ArmCpu;

#ifdef __cplusplus
extern "C" {
#endif

extern uint32_t arm_last_block;
extern uint32_t arm_thread_last_pc[16];
extern uint32_t arm_thread_last_lr[16];
/* Scheduler hook, once per block (runtime/kernel/hle.c). */
extern void (*arm_pump_hook)(void);
/* ARM_WATCH=<hex>: output registers when the block is reached (read-only). */
extern uint32_t arm_watch_pc;

void arm_trace_block(struct ArmCpu *c, uint32_t pc, uint32_t thumb);

/* Optional CTRTRC execution trace (tools/recomp/trace.py). */
void arm_trace_open(const char *path);
void arm_trace_close(void);
int arm_trace_is_open(void);
void arm_trace_svc(uint32_t imm);
void arm_trace_ipc(const char *service, uint32_t cmd_id);
void arm_trace_frame(void);
void arm_trace_event(uint32_t kind, uint32_t a, uint32_t b);

/* Diagnostics on abort / profiling (HLE_PERFMAP_FILE). */
void arm_trace_pc_ring_dump(unsigned count);
void arm_trace_thread_dump(int ti, unsigned n);
void arm_trace_thread_regs(int ti);
void arm_perfmap_report(void);

/* Emitted by the recompiler (ldr-pc jump tables). */
int arm_ldrpc_log_on(void);
void arm_ldrpc_log(unsigned t);

#ifdef __cplusplus
}
#endif

#endif
