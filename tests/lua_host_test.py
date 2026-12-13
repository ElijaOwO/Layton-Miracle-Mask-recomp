"""Builds and runs tests/lua_host_selftest.c (Lua mods, stage B).

  python tests/lua_host_test.py

Only synthetic scripts and a wrong guest memory (no game).
Checked:

* Sandbox: io/os/debug/package/dofile/loadfile/string.dump are absent,
  require only loads scripts/<name>.lua of the same mod (no C modules,
  no paths outside), load accepts no binary chunks,
  math.random is seeded deterministically (two runs equal), own environment per mod,
* API on the wrong memory: mem.read_*/write_* (sign, f32,
  invalid address = Lua error), input.get/input.set (only this VBlank,
  higher priority wins), host.mouse/key/set_cursor, guest.*, log,
* Error isolation: errors logged with traceback, only this mod disabled,
  syntax error in main.lua,
* Instruction budget: endless loop (also in pcall/xpcall/coroutine) is
  aborted, the mod is disabled, others keep running,
* Function hooks (stage C) on a wrong function table:
  address check, regs/entry, before/after/replace, return values,
  priority/conflict, errors and budget in the hook, flags.
"""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import build as portbuild  # noqa: E402

EXE = os.path.join(ROOT, "tools", "out", "lua_host_selftest.exe")
WORK = os.path.join(ROOT, "tools", "out", "lua_host_test")

FAILS = []


def check(cond, msg):
    print(("[OK]   " if cond else "[FAIL] ") + msg)
    if not cond:
        FAILS.append(msg)


def build():
    zig = portbuild.zig()
    os.makedirs(os.path.dirname(EXE), exist_ok=True)
    cmd = [zig, "cc", "-std=c11", "-O1",
           "-I", os.path.join(ROOT, "runtime", "modding"),
           "-I", os.path.join(ROOT, "runtime", "platform")] + portbuild.lua_flags() + [
           os.path.join(ROOT, "runtime", "modding", "lua_host.c"),
           os.path.join(ROOT, "tests", "lua_host_selftest.c")] + portbuild.lua_sources() + ["-o", EXE]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print("BUILD ERROR:\n" + p.stderr[-3000:])
        sys.exit(1)


def make_mods(name, mods):
    """mods: {folder: (priority, {relpath: text})}"""
    root = os.path.join(WORK, name)
    shutil.rmtree(root, ignore_errors=True)
    for folder, (prio, files) in mods.items():
        d = os.path.join(root, folder)
        os.makedirs(d, exist_ok=True)
        if prio is not None:
            with open(os.path.join(d, "mod.ini"), "w") as f:
                f.write("name = %s\npriority = %d\n" % (folder, prio))
        for rel, text in files.items():
            p = os.path.join(d, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                f.write(text)
    return root


def run(root, vblanks, budget=None, timeout=60, hooks=False):
    args = [EXE, root, str(vblanks)] + ([str(budget or 50000000)] if budget or hooks else [])
    args += ["hooks"] if hooks else []
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout


def flag_seq(out, idx):
    """Flag values of a function in order, repetitions collapsed."""
    seq = []
    for ln in lines(out, "[test] flags idx=%d " % idx):
        v = ln.split("f=")[1]
        if not seq or seq[-1] != v:
            seq.append(v)
    return seq


def lines(out, prefix):
    return [ln for ln in out.splitlines() if ln.startswith(prefix)]


SANDBOX = r'''
local absent = {}
for _, n in ipairs({"io", "os", "debug", "package", "dofile", "loadfile", "loadstring",
                    "warn"}) do
  if _G[n] ~= nil then absent[#absent + 1] = n end
end
if string.dump ~= nil then absent[#absent + 1] = "string.dump" end
log("absent-violations=" .. #absent .. " " .. table.concat(absent, ","))
log("have", type(string.format), type(table.insert), type(math.floor), type(utf8.char),
    type(coroutine.wrap), type(collectgarbage), type(pcall))
local ok1, e1 = pcall(require, "socket")
log("req-socket", ok1, (tostring(e1):find("not found") ~= nil))
local ok2 = pcall(require, "..\\..\\x")
local ok3 = pcall(require, "a/b")
log("req-path", ok2, ok3)
local bin = "\27Lua\84\0\25\147\13\10\26\10"
local f, err = load(bin)
log("load-bin", f == nil, (tostring(err):find("binary") ~= nil) or (tostring(err):find("attempt to load") ~= nil))
local g = load("return 1 + 2")
log("load-text", g and g())
log("rand", math.random(1, 1000000), math.random(1, 1000000))
math.randomseed()
log("rand0", math.random(1, 1000000))
local helper = require("lib.helper")
log("helper", helper.twice(21), require("lib.helper") == helper)
shared_global = "A"
on_load(function() log("onload", guest.frame(), input.get().a) end)
'''

HELPER = r'''
local M = {}
function M.twice(x) return 2 * x end
return M
'''

OTHER_ENV = r'''
on_load(function() log("other-sees", tostring(shared_global), mod.name) end)
'''

API = r'''
log("u8", mem.read_u8(0x100003), "u16", mem.read_u16(0x100002), "u32", string.format("%08X", mem.read_u32(0x100000)))
log("s8", mem.read_s8(0x1000FF), "s16", mem.read_s16(0x1000FE), "s32", mem.read_s32(0x1000FC))
mem.write_u32(0x100010, 0xDEADBEEF)
mem.write_u16(0x100014, -2)
mem.write_u8(0x100016, 0x1FF)
log("rw", string.format("%08X %04X %02X", mem.read_u32(0x100010), mem.read_u16(0x100014), mem.read_u8(0x100016)))
mem.write_f32(0x100020, 1.5)
log("f32", mem.read_f32(0x100020), string.format("%08X", mem.read_u32(0x100020)))
local ok, e = pcall(mem.read_u32, 0x200000)
log("bad-read", ok, (tostring(e):find("invalid") ~= nil))
ok, e = pcall(mem.write_u8, 0x0FFF, 1)
log("bad-write", ok, (tostring(e):find("invalid") ~= nil))
ok, e = pcall(mem.read_u8, -1)
log("bad-neg", ok)
ok, e = pcall(input.set, {a = true})
log("set-outside", ok)
local m = host.mouse()
log("mouse", m.x, m.y, m.inside_touch, m.down, m.over_window, m.top_x, m.top_y, m.inside_top)
log("keys", host.key("F5"), host.key("A"), pcall(host.key, "NOPE"))
host.set_cursor("crosshair")
log("cursor-bad", pcall(host.set_cursor, "fancy"))
on_frame(function(frame)
  local i = input.get()
  log("frame", frame, guest.frame(), guest.vblank(), guest.time_ns(), i.a, i.touch_x)
  if guest.vblank() == 2 then input.set{a = true, touch = true, touch_x = 400, touch_y = 7} end
  if guest.vblank() == 3 then input.set{start = true, circle_x = -500} ; log("after-set", input.get().start, input.get().circle_x) end
  if guest.vblank() == 4 then log("set-badfield", pcall(input.set, {zzz = true})) end
  if guest.vblank() == 5 then mem.write_u8(0x100000, 0x77) end
end)
'''

PRIO_LO = r'''
on_frame(function() if guest.vblank() == 1 then input.set{b = true, a = false} end end)
'''
PRIO_HI = r'''
on_frame(function() if guest.vblank() == 1 then input.set{b = false} end end)
'''

BAD = r'''
on_frame(function(frame)
  if guest.vblank() == 3 then local t = nil; return t.x end
  log("bad-alive", guest.vblank())
end)
'''
GOOD = r'''
on_frame(function() log("good-alive", guest.vblank()) end)
'''
SYNTAX = "this is not lua ((("

LOOP_PLAIN = r'''
on_frame(function() if guest.vblank() == 1 then while true do end end end)
'''
LOOP_PCALL = r'''
on_frame(function()
  if guest.vblank() == 1 then
    while true do pcall(function() while true do end end) end
  end
end)
'''
LOOP_XPCALL = r'''
on_frame(function()
  if guest.vblank() == 1 then
    while true do xpcall(function() while true do end end, function(e) return e end) end
  end
end)
'''
LOOP_CORO = r'''
on_frame(function()
  if guest.vblank() == 1 then
    while true do coroutine.resume(coroutine.create(function() while true do end end)) end
  end
end)
'''
LOOP_LOAD = "while true do end\n"

# Function hooks (stage C) on the wrong function table of the driver:
# 0x00100000 (idx 0, body r0 = 7), 0x00100100 (idx 1, body r0 *= 2),
# 0x00100201 stub without translation. Each VBlank the driver calls idx 0 and idx 1 with
# r0 = VBlank index, r1 = 100, sp = 0x0FFFFF00, lr = 0x00100050.
HOOKS = r'''
local F1 = 0x00100100
local ok, e = pcall(hook.before, 0x00100104, function() end)
log("err-mid", ok, e:find("is not a function start", 1, true) ~= nil, e:find("0x00100100", 1, true) ~= nil)
ok, e = pcall(hook.after, 0x00100200, function() end)
log("err-thumb", ok, e:find("without translation", 1, true) ~= nil)
ok, e = pcall(hook.before, 0x000FFFF0, function() end)
log("err-low", ok, e:find("before the first", 1, true) ~= nil)
log("err-fn", pcall(hook.replace, F1, 5))
local saved
hook.before(F1, function(r)
  saved = r
  log("before", r.r0, r.r1, string.format("%08X %08X %08X", r.pc, r.lr, r.sp))
  r.r1 = r.r1 + 1
  log("before-errs", pcall(function() r.pc = 1 end), pcall(function() return r.r16 end))
end)
hook.after(F1, function(r, entry)
  log("after", r.r0, r.r1, entry.r0, entry.r1, entry.r15 == F1, pcall(function() entry.r0 = 1 end))
  r.r0 = r.r0 + 1000
end)
on_frame(function()
  local v = guest.vblank()
  if v == 2 then
    log("outside", pcall(function() return saved.r0 end))
    hook.replace(F1, function(r) return r.r0 * 3, -1 end)
  end
  if v == 3 then hook.replace(F1, function(r) return nil end) end
  if v == 4 then hook.replace(F1, function(r) return true end) end
  if v == 5 then hook.replace(F1, function(r) return "x" end) end
end)
'''

# Two mods replace idx 0: higher priority wins (conflict logged);
# a third hangs with before in an endless loop (budget) and is
# disabled, the flags of idx 0 remain (replace of the others).
HOOK_LO = r'''hook.replace(0x00100000, function(r) return 11 end)'''
HOOK_HI = r'''hook.replace(0x00100000, function(r) return 22 end)'''
HOOK_LOOP = r'''hook.before(0x00100000, function(r) if guest.vblank() == 2 then while true do end end end)'''

# Entry conditions (hook.*(addr, fn, when)): idx 0 runs each VBlank with
# r0 = VBlank index, r1 = 100, lr = 0x00100050. Only matching entries
# reach Lua; otherwise the body runs as without a hook (wants = 0).
HOOK_COND = r'''
local F0 = 0x00100000
log("cond-errs", (pcall(hook.after, F0, function() end, {pc = 1})),
    (pcall(hook.after, F0, function() end, {r0 = "x"})),
    (pcall(hook.after, F0, function() end, {r0 = -1})),
    (pcall(hook.after, F0, function() end, {1})))
hook.after(F0, function(r, entry) log("cond-after", entry.r0, r.r0) end, {r0 = 3, lr = 0x00100050})
hook.replace(F0, function(r) return 55 end, {r0 = 4, r1 = 100})
hook.before(F0, function(r) log("cond-never", r.r0) end, {r1 = 99})
hook.before(F0, function(r) log("cond-never-lr", r.r0) end, {lr = 0x00100051})
-- A hook set inside a hook only runs on the next call (idx 1 once per VBlank; guest.vblank() counts from 1, set at 1, first run at 2).
local nested = 0
hook.after(0x00100100, function()
  nested = nested + 1
  if nested == 1 then hook.after(0x00100100, function() log("nested-ran", guest.vblank()) end) end
end)
'''


def main():
    build()
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)

    # Without Lua mods: inactive
    root = make_mods("empty", {"dataonly": (1, {"romfs/x.bin": "x"})})
    rc, out = run(root, 2)
    check(rc == 0 and "[test] init=0 active=0" in out and "mask=00000" in out,
          "without scripts/main.lua: Lua inactive, no override")

    # Sandbox
    root = make_mods("sandbox", {
        "sb": (1, {"scripts/main.lua": SANDBOX, "scripts/lib/helper.lua": HELPER}),
        "zz-other": (2, {"scripts/main.lua": OTHER_ENV}),
    })
    rc, out = run(root, 1)
    print(out, end="")
    log = "\n".join(lines(out, "[mod:sb]"))
    check(rc == 0 and "absent-violations=0" in log, "Sandbox: io/os/debug/package/dofile/loadfile/string.dump missing")
    check("have function function function function function function function" in log,
          "Sandbox: string/table/math/utf8/coroutine/collectgarbage/pcall present")
    check("req-socket false true" in log and "req-path false false" in log,
          "require: no C module, no paths outside scripts/")
    check("load-bin true true" in log and "load-text 3" in log, "load: binary chunk rejected, text works")
    check("helper 42 true" in log, "require: module from scripts/lib/ of the same mod, cached")
    check("onload 0 false" in log, "on_load after the main chunk")
    check("[mod:zz-other] other-sees nil zz-other" in out, "own environment per mod (global variables separated)")
    rnd = [ln for ln in lines(out, "[mod:sb] rand")]
    rc2, out2 = run(root, 1)
    check(len(rnd) == 2 and rnd == lines(out2, "[mod:sb] rand"), "math.random seeded fixed (two runs equal)")

    # API
    root = make_mods("api", {"api": (0, {"scripts/main.lua": API})})
    rc, out = run(root, 7)
    print(out, end="")
    log = "\n".join(lines(out, "[mod:api]"))
    check("u8 3 u16 770 u32 03020100" in log, "mem.read_u8/u16/u32 little-endian")
    check("s8 -1 s16 -2 s32 -66052" in log, "mem.read_s8/s16/s32 signed")
    check("rw DEADBEEF FFFE FF" in log, "mem.write_u32/u16/u8 (values masked)")
    check("f32 1.5 3FC00000" in log, "mem.write_f32/read_f32")
    check("bad-read false true" in log and "bad-write false true" in log and "bad-neg false" in log,
          "invalid address = Lua error")
    check("set-outside false" in log, "input.set outside on_frame = error")
    check("mouse 12 34 true false true 52 274 false" in log, "host.mouse (incl. top_x/top_y/inside_top)")
    check("keys true false false" in log, "host.key (unknown name = error)")
    check("[test] cursor=2" in out and "cursor-bad false" in log, "host.set_cursor")
    fr = [ln.split()[2:] for ln in lines(out, "[mod:api] frame")]
    ok = len(fr) == 7 and all(fr[k][0] == str(k // 2) and fr[k][1] == str(k // 2) and fr[k][2] == str(k + 1)
                               and fr[k][3] == str(k * 16666667) for k in range(7))
    check(ok, "on_frame(frame), guest.frame/vblank/time_ns je VBlank")
    check(all(fr[k][4] == ("true" if k & 1 else "false") and fr[k][5] == "100" for k in range(7)),
          "input.get returns the base input")
    vb = {int(ln.split()[1].split("=")[1]): ln for ln in lines(out, "[test] vbl=")}
    check("mask=00000" in vb[0] and "mask=00000" in vb[4], "no override without input.set")
    check("mask=1C001" in vb[1] and "a=1" in vb[1] and "touch=1,319,7" in vb[1],
          "input.set: key/touch set, coordinates clamped")
    check("mask=01040" in vb[2] and "start=1" in vb[2] and "circle=-156,0" in vb[2] and
          "after-set true -156" in log, "input.set: circle clamped, input.get sees the override")
    check("set-badfield false" in log, "input.set: unknown field = error")
    check("w0=03020177" in out, "mem.write_u8 im Frame-Callback")

    # Priority
    root = make_mods("prio", {"lo": (1, {"scripts/main.lua": PRIO_LO}),
                              "hi": (9, {"scripts/main.lua": PRIO_HI})})
    rc, out = run(root, 2)
    vb = lines(out, "[test] vbl=0")
    check(vb and "mask=00003" in vb[0] and "a=0 b=0" in vb[0], "input.set: higher priority wins per field")

    # Error isolation
    root = make_mods("errors", {"bad": (0, {"scripts/main.lua": BAD}),
                                "good": (0, {"scripts/main.lua": GOOD}),
                                "syntax": (0, {"scripts/main.lua": SYNTAX})})
    rc, out = run(root, 6)
    print("\n".join(ln for ln in out.splitlines() if "error" in ln or "disabled" in ln or "traceback" in ln))
    check(rc == 0 and "[mod:bad] error:" in out and "stack traceback" in out and
          "bad/scripts/main.lua:3" in out, "runtime error logged with mod name, file:line and traceback")
    check(lines(out, "[mod:bad] bad-alive") == ["[mod:bad] bad-alive 1", "[mod:bad] bad-alive 2"],
          "faulty mod not called again afterwards")
    check(len(lines(out, "[mod:good] good-alive")) == 6, "other mod keeps running")
    check("[mod:syntax] error:" in out and "[mod:syntax] disabled" in out, "syntax error in main.lua isolated")

    # Instruction budget
    for name, src in [("plain", LOOP_PLAIN), ("pcall", LOOP_PCALL), ("xpcall", LOOP_XPCALL),
                      ("coro", LOOP_CORO)]:
        root = make_mods("budget-" + name, {"loop": (0, {"scripts/main.lua": src}),
                                            "good": (0, {"scripts/main.lua": GOOD})})
        try:
            rc, out = run(root, 4, budget=2000000, timeout=60)
        except subprocess.TimeoutExpired:
            check(False, "Budget %s: timeout" % name)
            continue
        check(rc == 0 and "instruction budget" in out and "[mod:loop] disabled" in out and
              len(lines(out, "[mod:good] good-alive")) == 4,
              "Budget: infinite loop (%s) aborted, other mod keeps running" % name)
    root = make_mods("budget-load", {"loop": (0, {"scripts/main.lua": LOOP_LOAD})})
    rc, out = run(root, 1, budget=2000000)
    check(rc == 0 and "instruction budget" in out, "budget also applies in the main chunk")

    # Function hooks (stage C)
    root = make_mods("hooks", {"hk": (0, {"scripts/main.lua": HOOKS})})
    rc, out = run(root, 6, hooks=True)
    print(out, end="")
    log = "\n".join(lines(out, "[mod:hk]"))
    calls = [ln for ln in lines(out, "[test] call idx=1")]
    check(rc == 0 and "err-mid false true true" in log, "hook: not a function start = error with nearest start before")
    check("err-thumb false true" in log and "err-low false true" in log and "err-fn false" in log,
          "hook: stub without translation, address before first function, missing function = error")
    check("before 0 100 00100100 00100050 0FFFFF00" in log and "before-errs false false" in log,
          "hook.before: read regs.r0/r1/pc/lr/sp, pc not writable, unknown register = error")
    check("after 0 101 0 101 true false" in log, "hook.after: result and entry (read-only), change from before visible")
    check("outside false" in log, "regs outside a hook = error")
    check(len(calls) == 6 and "r0=000003E8 r1=00000065 replaced=0" in calls[0],
          "before/after wrap the body (r0 = 2*0 + 1000)")
    check(len(calls) == 6 and "r0=000003EB r1=FFFFFFFF replaced=1" in calls[1],
          "hook.replace: two return values -> r0, r1 (masked), body dropped")
    check(len(calls) == 6 and "r0=000003EA r1=00000065 replaced=1" in calls[2], "hook.replace: nil = r0 unchanged")
    check(len(calls) == 6 and "r0=000003E9" in calls[3], "hook.replace: true = 1")
    check(len(calls) == 6 and "r0=00000008 r1=00000065 replaced=0" in calls[4] and
          "r0=0000000A" in calls[5] and "return value must be nil, integer or boolean" in out and
          "[mod:hk] disabled" in out,
          "hook.replace: wrong return type = error, mod off, body runs, hooks gone")
    check(flag_seq(out, 1) == ["1", "3", "7", "0"], "flags follow the hooks (before, after, replace, disabled)")
    check("[test] flags-end 0 0 0" in out, "mlua_shutdown takes back all flags")

    root = make_mods("hooks-prio", {"lo": (1, {"scripts/main.lua": HOOK_LO}),
                                    "hi": (5, {"scripts/main.lua": HOOK_HI}),
                                    "loop": (0, {"scripts/main.lua": HOOK_LOOP})})
    rc, out = run(root, 4, budget=2000000, hooks=True)
    c0 = lines(out, "[test] call idx=0")
    check("[mods] conflict: hook.replace 0x00100000 in lo and hi, hi wins" in out,
          "hook.replace in two mods: conflict logged")
    check(len(c0) == 4 and all("r0=00000016 r1=00000064 replaced=1" in c for c in c0),
          "hook.replace: higher priority wins")
    check("instruction budget" in out and "[mod:loop] disabled" in out and
          flag_seq(out, 0) == ["1", "5", "4", "0"],
          "budget applies in the hook; mod off, flags recomputed without its hooks")

    root = make_mods("hooks-cond", {"cond": (0, {"scripts/main.lua": HOOK_COND})})
    rc, out = run(root, 6, hooks=True)
    log = "\n".join(lines(out, "[mod:cond]"))
    w0 = [ln.split("f=")[1] for ln in lines(out, "[test] wants idx=0")]
    c0 = lines(out, "[test] call idx=0")
    check(rc == 0 and "cond-errs false false false false" in log,
          "hook condition: pc, non-integer, negative value, non-register name = error")
    check(w0 == ["0", "0", "0", "2", "4", "0"], "hook condition: only matching entries want a hook")
    check(lines(out, "[mod:cond] cond-after") == ["[mod:cond] cond-after 3 7"] and "cond-never" not in log,
          "hook condition: after only with r0 = 3 and matching lr, before never with r1 = 99 or wrong lr")
    check(lines(out, "[mod:cond] nested-ran")[:1] == ["[mod:cond] nested-ran 2"],
          "hook set inside a hook only runs on the next call")
    check(len(c0) == 6 and "r0=00000037 r1=00000064 replaced=1" in c0[4] and
          all("r0=00000007 r1=00000064 replaced=0" in c0[i] for i in (0, 1, 2, 3, 5)),
          "hook condition: replace only with r0 = 4, otherwise body")

    print("%d errors" % len(FAILS))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
