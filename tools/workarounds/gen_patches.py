"""Text replacements in the generated C (build/gen_tables.c, build/gen_partNN.c).

Technical debt. Goal: be able to delete this file.

Currently empty. The earlier replacement in fn_0028EE00 (srv name length
`cmp r2,#8` -> `#9`) was unnecessary: `fn_0028F5E8` (strlen) correctly returns 8
in the port for "gsp::Gpu"/"hid:USER" (evidence: [srvname] len=8, test
tests/mvp_selftest.py::strlen_word_loop). The cause of the old deviation was
the missing post-index writeback for `ldr r1,[r0],#4` in the recompiler, which
is generated now.
"""


def apply(paths):
    """paths: the generated .c files (tools/buildenv.py gen_sources). A
    replacement must be applied to whichever file contains the function; there
    are none at the moment, so nothing is read or written."""
    return 0
