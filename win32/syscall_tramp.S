// Native Windows ARM64 syscall trampoline and thread-entry helpers for neon-3d.
// Preserves ALL engine registers x0..x30, q0..q31, and FPCR across every syscall,
// while restoring the genuine Windows TEB into x18 before calling C / Win32 APIs.

    .text
    .align 4

    .extern win32_syscall_dispatch
    .extern g_wpool_base
    .extern g_teb_table

// -----------------------------------------------------------------------------
// void win32_host_entry(void)
// Called via:
//   stp x29, x30, [sp, #-16]!
//   bl  win32_svc_tramp          ; x30 = return PC in engine blob
//   ; inside win32_svc_tramp:
//   stp x16, x17, [sp, #-16]!    ; [sp+0]=orig_x16, [sp+8]=orig_x17, [sp+16]=orig_x29, [sp+24]=orig_x30
//   adr x16, win32_host_entry_ptr
//   ldr x16, [x16]
//   br  x16
// -----------------------------------------------------------------------------
    .globl win32_host_entry
    .align 4
win32_host_entry:
    // Allocate Win32RegFrame (0x320 bytes = 800 bytes, 16-byte aligned):
    //   0x000..0x0FF: x[0..31] (x[30] = return PC, x[31] = caller_sp_before_svc)
    //   0x100..0x2FF: q[0..31]
    //   0x300:        saved FPCR
    //   0x308:        reserved
    sub sp, sp, #0x320

    // Save x0..x15
    stp x0,  x1,  [sp, #0x00]
    stp x2,  x3,  [sp, #0x10]
    stp x4,  x5,  [sp, #0x20]
    stp x6,  x7,  [sp, #0x30]
    stp x8,  x9,  [sp, #0x40]
    stp x10, x11, [sp, #0x50]
    stp x12, x13, [sp, #0x60]
    stp x14, x15, [sp, #0x70]

    // Copy original x16, x17 from [sp + 0x320] into frame->x[16..17]
    ldr x16, [sp, #0x320]
    ldr x17, [sp, #0x328]
    stp x16, x17, [sp, #0x80]

    // Save x18..x28
    stp x18, x19, [sp, #0x90]
    stp x20, x21, [sp, #0xA0]
    stp x22, x23, [sp, #0xB0]
    stp x24, x25, [sp, #0xC0]
    stp x26, x27, [sp, #0xD0]
    str x28,      [sp, #0xE0]

    // Copy original x29 from [sp + 0x330] into frame->x[29], save return PC (x30) into frame->x[30]
    ldr x16, [sp, #0x330]
    str x16, [sp, #0xE8]
    str x30, [sp, #0xF0]
    add x16, sp, #0x340
    str x16, [sp, #0xF8]

    // Save q0..q31
    stp q0,  q1,  [sp, #0x100]
    stp q2,  q3,  [sp, #0x120]
    stp q4,  q5,  [sp, #0x140]
    stp q6,  q7,  [sp, #0x160]
    stp q8,  q9,  [sp, #0x180]
    stp q10, q11, [sp, #0x1A0]
    stp q12, q13, [sp, #0x1C0]
    stp q14, q15, [sp, #0x1E0]
    stp q16, q17, [sp, #0x200]
    stp q18, q19, [sp, #0x220]
    stp q20, q21, [sp, #0x240]
    stp q22, q23, [sp, #0x260]
    stp q24, q25, [sp, #0x280]
    stp q26, q27, [sp, #0x2A0]
    stp q28, q29, [sp, #0x2C0]
    stp q30, q31, [sp, #0x2E0]

    // Save engine FPCR
    mrs x9, fpcr
    str x9, [sp, #0x300]

    // Restore genuine Windows TEB into x18 based on sp vs g_wpool_base:
    //   if (sp - g_wpool_base < 32 * 64KiB) tid = (sp - g_wpool_base) >> 16; else tid = 0;
    adrp x9, g_wpool_base
    ldr  x9, [x9, :lo12:g_wpool_base]
    cbz  x9, 1f
    mov  x10, sp
    sub  x11, x10, x9
    mov  x12, #0x200000          // 32 * 64 KiB
    cmp  x11, x12
    b.hs 1f
    lsr  x11, x11, #16
    b    2f
1:
    mov  x11, #0
2:
    adrp x9, g_teb_table
    add  x9, x9, :lo12:g_teb_table
    ldr  x18, [x9, x11, lsl #3]

    // Standard Windows ARM64 C call: win32_syscall_dispatch(Win32RegFrame *frame)
    mov  x0, sp
    mov  x29, sp
    bl   win32_syscall_dispatch

    // Restore engine FPCR
    ldr  x9, [sp, #0x300]
    msr  fpcr, x9

    // Restore q0..q31
    ldp q0,  q1,  [sp, #0x100]
    ldp q2,  q3,  [sp, #0x120]
    ldp q4,  q5,  [sp, #0x140]
    ldp q6,  q7,  [sp, #0x160]
    ldp q8,  q9,  [sp, #0x180]
    ldp q10, q11, [sp, #0x1A0]
    ldp q12, q13, [sp, #0x1C0]
    ldp q14, q15, [sp, #0x1E0]
    ldp q16, q17, [sp, #0x200]
    ldp q18, q19, [sp, #0x220]
    ldp q20, q21, [sp, #0x240]
    ldp q22, q23, [sp, #0x260]
    ldp q24, q25, [sp, #0x280]
    ldp q26, q27, [sp, #0x2A0]
    ldp q28, q29, [sp, #0x2C0]
    ldp q30, q31, [sp, #0x2E0]

    // Restore return PC (x30), x18..x28, x0..x15
    ldr x30,      [sp, #0xF0]
    ldr x28,      [sp, #0xE0]
    ldp x26, x27, [sp, #0xD0]
    ldp x24, x25, [sp, #0xC0]
    ldp x22, x23, [sp, #0xB0]
    ldp x20, x21, [sp, #0xA0]
    ldp x18, x19, [sp, #0x90]
    ldp x14, x15, [sp, #0x70]
    ldp x12, x13, [sp, #0x60]
    ldp x10, x11, [sp, #0x50]
    ldp x8,  x9,  [sp, #0x40]
    ldp x6,  x7,  [sp, #0x30]
    ldp x4,  x5,  [sp, #0x20]
    ldp x2,  x3,  [sp, #0x10]
    ldp x0,  x1,  [sp, #0x00]

    add sp, sp, #0x320
    ldp x16, x17, [sp], #16
    ret

// -----------------------------------------------------------------------------
// void win32_enter_start(void *entry_pc, void *linux_sp)
// -----------------------------------------------------------------------------
    .globl win32_enter_start
    .align 4
win32_enter_start:
    mov sp, x1
    br  x0

// -----------------------------------------------------------------------------
// void win32_enter_worker(void *worker_pc, void *child_sp, const uint64_t regs[32])
// -----------------------------------------------------------------------------
    .globl win32_enter_worker
    .align 4
win32_enter_worker:
    mov x16, x0                  // worker_pc
    add x9,  x1, #0x20
    mov x10, #0xF000
    sub x10, x1, x10
    str x9,  [x18, #0x08]        // TEB.NtTib.StackBase
    str x10, [x18, #0x10]        // TEB.NtTib.StackLimit
    mov sp,  x1                  // child_sp inside arena + OFF_WSTACK
    mov x17, x2                  // regs[]
    ldp x19, x20, [x17, #0x98]
    ldp x21, x22, [x17, #0xA8]
    ldp x23, x24, [x17, #0xB8]
    ldp x25, x26, [x17, #0xC8]
    ldp x27, x28, [x17, #0xD8]
    mov x0,  #0
    br  x16

// -----------------------------------------------------------------------------
// void win32_call_audio_mix(void *fn, void *arena, void *state, int16_t *pcm, uint32_t frames)
// Preserves Windows ARM64 callee-saved FP/SIMD regs d8..d15 and x29/x30 (x18 untouched).
// -----------------------------------------------------------------------------
    .globl win32_call_audio_mix
    .align 4
win32_call_audio_mix:
    stp x29, x30, [sp, #-80]!
    mov x29, sp
    stp d8,  d9,  [sp, #16]
    stp d10, d11, [sp, #32]
    stp d12, d13, [sp, #48]
    stp d14, d15, [sp, #64]
    mov x16, x0
    mov x0,  x1
    mov x1,  x2
    mov x2,  x3
    mov w3,  w4
    blr x16
    ldp d8,  d9,  [sp, #16]
    ldp d10, d11, [sp, #32]
    ldp d12, d13, [sp, #48]
    ldp d14, d15, [sp, #64]
    ldp x29, x30, [sp], #80
    ret

// -----------------------------------------------------------------------------
// void win32_call_audio_trigger(void *fn, void *arena, uint32_t preset, uint32_t delay, float gL, float gR)
// s0=gL, s1=gR already in place per AAPCS64!
// -----------------------------------------------------------------------------
    .globl win32_call_audio_trigger
    .align 4
win32_call_audio_trigger:
    stp x29, x30, [sp, #-16]!
    mov x29, sp
    mov x16, x0
    mov x0,  x1
    mov w1,  w2
    mov w2,  w3
    blr x16
    ldp x29, x30, [sp], #16
    ret
