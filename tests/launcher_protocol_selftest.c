/* Self-test of the launcher's builder protocol parser (launcher/protocol.h). */
#include <stdio.h>
#include <string.h>

#include "protocol.h"

static int g_fail = 0;

static void expect(const char *line, pl_kind kind, int n, int m, int pct, const char *text) {
    pl_event e = pl_parse(line);
    int ok = e.kind == kind && e.n == n && e.m == m && e.pct == pct &&
             (text == NULL || strcmp(e.text, text) == 0);
    printf("%s '%s'\n", ok ? "ok" : "ERROR", line);
    if (!ok) g_fail = 1;
}

int main(void) {
    expect("@step 5/6 Recompiling and compiling (takes several minutes)", PL_STEP, 5, 6, 0,
           "Recompiling and compiling (takes several minutes)");
    expect("@step 1/3 Checking the game files", PL_STEP, 1, 3, 0, "Checking the game files");
    expect("@step 2/6", PL_STEP, 2, 6, 0, "");
    expect("@progress 0", PL_PROGRESS, 0, 0, 0, NULL);
    expect("@progress 42", PL_PROGRESS, 0, 0, 42, NULL);
    expect("@progress 100", PL_PROGRESS, 0, 0, 100, NULL);
    expect("@progress 250", PL_PROGRESS, 0, 0, 100, NULL);
    expect("@progress -3", PL_PROGRESS, 0, 0, 0, NULL);
    expect("@error This is not a 3DS cartridge dump (.3ds).", PL_ERROR, 0, 0, 0,
           "This is not a 3DS cartridge dump (.3ds).");
    expect("@done C:/Game/out/port.exe", PL_DONE, 0, 0, 0, "C:/Game/out/port.exe");
    expect("@warning untested version: North American (CTR-P-AKKE)", PL_WARNING, 0, 0, 0,
           "untested version: North American (CTR-P-AKKE)");
    expect("@version tested European (CTR-P-AKKP)", PL_VERSION, 1, 0, 0,
           "European (CTR-P-AKKP)");
    expect("@version untested North American (CTR-P-AKKE)", PL_VERSION, 0, 0, 0,
           "North American (CTR-P-AKKE)");
    /* malformed or not at column 0 or other tags: plain log */
    expect("@step x/y nope", PL_LOG, 0, 0, 0, NULL);
    expect("@progress abc", PL_LOG, 0, 0, 0, NULL);
    expect("@progressive 5", PL_LOG, 0, 0, 0, NULL);
    expect("@version maybe European", PL_LOG, 0, 0, 0, NULL);
    expect("@versions tested x", PL_LOG, 0, 0, 0, NULL);
    expect("@errors", PL_LOG, 0, 0, 0, NULL);
    expect("  @error indented child output", PL_LOG, 0, 0, 0, NULL);
    expect("> python extract.py", PL_LOG, 0, 0, 0, NULL);
    expect("", PL_LOG, 0, 0, 0, NULL);
    return g_fail;
}
