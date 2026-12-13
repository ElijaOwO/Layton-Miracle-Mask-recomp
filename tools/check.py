"""Gate before every commit.

  python tools/check.py            # tests + build (runtime)
  python tools/check.py --full     # incl. complete regeneration of the C code
  python tools/check.py --quick    # tests only, no build/run
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def step(name, cmd, timeout=1800):
    print("==", name)
    p = subprocess.run(cmd, cwd=str(ROOT), timeout=timeout)
    if p.returncode != 0:
        print("FAILED:", name)
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out-dir", default="",
                    help="build output folder (tools/build.py --out-dir), e.g. ..\work\mm\out")
    ap.add_argument("--build-dir", default="",
                    help="build folder for gen_*.c/.o (tools/build.py --build-dir)")
    a = ap.parse_args()
    py = sys.executable
    step("Recompiler semantics", [py, "tests/mvp_selftest.py"])
    step("PICA register map", [py, "tools/test_pica_c.py"])
    if a.quick:
        print("OK (quick)")
        return
    dirs = (["--out-dir", a.out_dir] if a.out_dir else []) +         (["--build-dir", a.build_dir] if a.build_dir else [])
    step("Build", [py, "tools/build.py"] + dirs + ([] if a.full else ["--no-gen"]))
    step("Launcher build", [py, "tools/build_launcher.py"])
    step("Tool self-test", [py, "tools/selftest_tools.py"])
    # Runtime self-tests (C): previously not part of the gate -> an HW renderer
    # commit with 16 failing hw_test cases was accepted (2026-11-25). The
    # HW test runs on WARP so that it is reproducible without a graphics card.
    for t in ["dsp_hle_test", "audio_test", "y2r_test", "framebuffer_test",
              "fs_archive_test", "frame_clock_test", "sched_selftest", "hid_ring_test",
              "lighting_test", "vs_test", "romfs_overlay_test", "lua_host_test",
              "trace_test", "hid_shmem_test", "ini_edit_test", "launcher_protocol_test"]:
        step("Runtime self-test " + t, [py, "tests/%s.py" % t], timeout=300)
    step("HW renderer self-test (WARP)", [py, "tests/hw_test.py", "--warp"], timeout=600)
    print("OK")


if __name__ == "__main__":
    main()
