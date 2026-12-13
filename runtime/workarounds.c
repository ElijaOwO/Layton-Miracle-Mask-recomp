/* Runtime helpers for game-specific workarounds.
 *
 * Technical debt. Only called from code that
 * tools/workarounds/block_hooks.json inserts into the recompiled code.
 * Miracle Mask needs no workaround, so this file is empty; it stays as the
 * one sanctioned place for runtime workaround helpers.
 */

/* ISO C needs at least one declaration per translation unit. */
typedef int workarounds_empty_unit;
