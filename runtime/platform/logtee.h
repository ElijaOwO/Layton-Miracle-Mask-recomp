/* Console/log output of the port (work package 7).
 *
 * port.exe is a Windows program without its own console. Everything the
 * runtime writes to stdout/stderr lands in a log file
 * (<exe folder>/logs/port-YYYYMMDD-HHMMSS.log, the last LOG_KEEP are kept)
 * when log_init(1) is used (development builds always; release builds only
 * with port.ini [debug] log_file = 1 or --log-file, see main.c) and additionally
 *   - to the original stdout/stderr, if the caller has redirected them
 *     (pipes of the tools, e.g. check.py), and
 *   - to a console window, if log_open_console() was called
 *     (--console or port.ini [debug] console = 1).
 * Pure host output, no guest state. */
#ifndef LOGTEE_H
#define LOGTEE_H

#define LOG_KEEP 10

/* Very beginning of main(): redirect stdout/stderr (to the caller's pipes and
 * the console, see above) and, if to_file != 0, also create the log file.
 * With to_file == 0 no logs/ folder and no file is created.
 * Returns 1 = log file active. */
int log_init(int to_file);
/* Show console: attach to the caller's console (start from a
 * terminal) or open a new one. No effect if stdout already goes to
 * a console. */
void log_open_console(void);
/* Path of the current log file ("" without log). */
const char *log_path(void);

#endif
