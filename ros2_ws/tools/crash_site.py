"""起動の途中で落ちる場所（どの DLL の、どの関数の近くか）を記録する（F269 の原因調べ）.

  pixi run python tools/crash_site.py <出力 json> <起動の回数> <ROS_DOMAIN_ID の始め> <並べる数> [RMW の名前か -] [fresh]
fresh を付けると、起動のたびに次のドメイン番号を使う（その番号の共有メモリの受け口を初めて作る場合）。
環境変数：NODES=6 で同時に起動する数。共有メモリを止めるには FASTRTPS_DEFAULT_PROFILES_FILE=config/udp_only.xml
（FASTDDS_BUILTIN_TRANSPORTS=UDPv4 では止まらなかった。落ちたときの呼び出しの列に共有メモリの準備が出る）。
start_hang.py と同じ 3 つのプロセスを同時に起動する。ここでは各プロセスを Windows のデバッガとして見張り、
メモリの違反（0xC0000005）が処理されずに落ちるとき、落ちたスレッドの呼び出しの列を DLL の公開名で残す。
デバッガ用の遅いヒープは切る（_NO_DEBUG_HEAP=1）が、見張ると時間の具合は少し変わる。割合は start_hang.py と直接は比べない。
"""
import ctypes as C
import ctypes.wintypes as W
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

K32 = C.WinDLL("kernel32", use_last_error=True); DBG = C.WinDLL("dbghelp", use_last_error=True)
N = int(os.environ.get("NODES", 3))          # 1 つのドメインで同時に起動する数（3〜6）
WAIT = float(os.environ.get("WAIT", 25)); LINKED = "linked"      # つながるのを待つ秒数
ROOT = str(Path(__file__).resolve().parents[2]) + os.sep
SYM = threading.Lock()                       # dbghelp は 1 度に 1 つのスレッドだけ
DBG_CONTINUE, NOT_HANDLED = 0x00010002, 0x80010001


class EXREC(C.Structure):
    _fields_ = [("code", W.DWORD), ("flags", W.DWORD), ("rec", C.c_void_p), ("addr", C.c_void_p), ("n", W.DWORD), ("info", C.c_uint64 * 15)]


class U(C.Union):
    _fields_ = [("ex", EXREC), ("raw", C.c_byte * 152), ("hfile", W.HANDLE), ("exit", W.DWORD)]


class EVENT(C.Structure):
    _fields_ = [("code", W.DWORD), ("pid", W.DWORD), ("tid", W.DWORD), ("u", U), ("first", W.DWORD)]


class ADDR(C.Structure):
    _fields_ = [("off", C.c_uint64), ("seg", W.WORD), ("mode", W.DWORD)]


class FRAME(C.Structure):
    _fields_ = [("pc", ADDR), ("ret", ADDR), ("fp", ADDR), ("sp", ADDR), ("bs", ADDR), ("ft", C.c_void_p), ("par", C.c_uint64 * 4),
                ("far", W.BOOL), ("virt", W.BOOL), ("res", C.c_uint64 * 3), ("kd", C.c_byte * 128)]


class SYMB(C.Structure):
    _fields_ = [("size", W.ULONG), ("type", W.ULONG), ("res", C.c_uint64 * 2), ("idx", W.ULONG), ("sz", W.ULONG), ("base", C.c_uint64), ("flags", W.ULONG),
                ("val", C.c_uint64), ("addr", C.c_uint64), ("reg", W.ULONG), ("scope", W.ULONG), ("tag", W.ULONG), ("len", W.ULONG), ("maxlen", W.ULONG), ("name", C.c_char * 1024)]


for f, r, a in [(DBG.SymInitializeW, W.BOOL, [W.HANDLE, W.LPCWSTR, W.BOOL]), (DBG.SymCleanup, W.BOOL, [W.HANDLE]),
                (DBG.SymFromAddr, W.BOOL, [W.HANDLE, C.c_uint64, C.c_void_p, C.c_void_p]), (DBG.SymGetModuleBase64, C.c_uint64, [W.HANDLE, C.c_uint64]),
                (DBG.SymFunctionTableAccess64, C.c_void_p, [W.HANDLE, C.c_uint64]),
                (DBG.StackWalk64, W.BOOL, [W.DWORD, W.HANDLE, W.HANDLE, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p]),
                (K32.OpenThread, W.HANDLE, [W.DWORD, W.BOOL, W.DWORD]), (K32.GetThreadContext, W.BOOL, [W.HANDLE, C.c_void_p]), (K32.CloseHandle, W.BOOL, [W.HANDLE]),
                (K32.ReadProcessMemory, W.BOOL, [W.HANDLE, C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p]),
                (K32.K32GetModuleFileNameExW, W.DWORD, [W.HANDLE, C.c_void_p, W.LPWSTR, W.DWORD]),
                (K32.SuspendThread, W.DWORD, [W.HANDLE]), (K32.ResumeThread, W.DWORD, [W.HANDLE]), (K32.WaitForDebugEvent, W.BOOL, [C.c_void_p, W.DWORD]), (K32.ContinueDebugEvent, W.BOOL, [W.DWORD, W.DWORD, W.DWORD])]:
    f.restype, f.argtypes = r, a


def where(h, pc):
    base = DBG.SymGetModuleBase64(h, pc)
    if not base:
        return hex(pc)
    b = C.create_unicode_buffer(600); K32.K32GetModuleFileNameExW(h, C.c_void_p(base), b, 600); m = os.path.basename(b.value)
    s = SYMB(size=88, maxlen=1000); d = C.c_uint64()
    n = f" {s.name.decode(errors='replace')}+{d.value:#x}" if DBG.SymFromAddr(h, pc, C.byref(d), C.byref(s)) else ""
    return f"{m}+{pc - base:#x}{n}"


def read(h, a, n):
    b = C.create_string_buffer(n); return b.raw if a and K32.ReadProcessMemory(h, C.c_void_p(a), b, n, None) else b""


def cpp(h, ex):
    """C++ の例外の型の名前と、std::exception なら what() の文字列"""
    if ex.n < 4:
        return "?"
    u32 = lambda a: int.from_bytes(read(h, a, 4), "little"); u64 = lambda a: int.from_bytes(read(h, a, 8), "little"); base = ex.info[3]      # noqa: E731, E702
    arr = base + u32(ex.info[2] + 12); td = base + u32(base + u32(arr + 4) + 4); cut = lambda b: b.split(b"\0")[0].decode("ascii", "replace")      # noqa: E731, E702
    name = cut(read(h, td + 16, 200)); obj = ex.info[1]
    if "interprocess_exception" in name:      # 並び：仮想表 8、std::exception 16、番号 2 つ、std::string（16 字未満なら中に入る）
        n, cap = u64(obj + 48), u64(obj + 56); m = read(h, obj + 32 if cap < 16 else u64(obj + 32), min(n, 200))
        return f"{name} | Windows の番号 {u32(obj + 24)} 種類 {u32(obj + 28)} {m.decode('mbcs', 'replace')}"
    return name + " | " + cut(read(h, u64(obj + 8), 200))


def stack(h, tid):
    """落ちたスレッドの呼び出しの列（x64）"""
    raw = C.create_string_buffer(1232 + 16); ctx = (C.addressof(raw) + 15) & ~15
    C.c_uint32.from_address(ctx + 0x30).value = 0x10000F          # ContextFlags = CONTEXT_FULL ほか
    t = K32.OpenThread(0x1FFFFF, False, tid)
    if not K32.GetThreadContext(t, ctx):
        K32.CloseHandle(t); return ["?"]
    reg = lambda o: C.c_uint64.from_address(ctx + o).value      # noqa: E731
    out = ["regs " + " ".join(f"{k}={reg(o):#x}" for k, o in zip("rax rcx rdx rbx rsp rbp rsi rdi r8 r9".split(), range(0x78, 0xC8, 8))) + " code " + read(h, reg(0xF8), 16).hex()]
    with SYM:
        DBG.SymInitializeW(h, None, True); f = FRAME(); f.pc.off, f.fp.off, f.sp.off = reg(0xF8), reg(0xA0), reg(0x98); f.pc.mode = f.fp.mode = f.sp.mode = 3
        while len(out) < 40 and DBG.StackWalk64(0x8664, h, t, C.byref(f), ctx, None, C.cast(DBG.SymFunctionTableAccess64, C.c_void_p), C.cast(DBG.SymGetModuleBase64, C.c_void_p), None) and f.pc.off:
            out.append(where(h, f.pc.off))
        DBG.SymCleanup(h)
    K32.CloseHandle(t); return out


def watch(kind, env, path, stop, res):
    """1 つのプロセスを起動して見張る。デバッガの待ちは、起動したのと同じスレッドで行う決まり"""
    me = str(Path(__file__).with_name("start_hang.py")); ev = EVENT(); av = []; thrown = []; hang = []; main = None
    with open(path, "w") as f:
        p = subprocess.Popen([sys.executable, me, "role", kind], env=env, stdout=f, stderr=subprocess.STDOUT, creationflags=2); h = int(p._handle)     # DEBUG_ONLY_THIS_PROCESS
        killed = False
        while True:
            if stop.is_set() and not killed:
                if LINKED not in Path(path).read_text(encoding="utf-8", errors="replace") and main:      # つながっていない：主スレッドの居場所を 0.5 秒おいて 2 回
                    for _ in range(2):
                        t = K32.OpenThread(0x1FFFFF, False, main); K32.SuspendThread(t); hang.append(stack(h, main)); K32.ResumeThread(t); K32.CloseHandle(t); time.sleep(0.5)
                p.kill(); killed = True
            if not K32.WaitForDebugEvent(C.byref(ev), 100):
                continue
            how = DBG_CONTINUE
            if ev.code == 1:
                c = ev.u.ex.code
                if c == 0xE06D7363 and not killed:
                    thrown.append((ev.tid, cpp(h, ev.u.ex)))
                if c in (0xC0000005, 0xC0000374, 0xC0000409, 0xC00000FD) and not killed:
                    av.append(dict(code=hex(c), first=bool(ev.first), rw=int(ev.u.ex.info[0]), target=hex(ev.u.ex.info[1]), stack=stack(h, ev.tid), thrown=[x for t, x in thrown if t == ev.tid][-6:]))
                how = DBG_CONTINUE if c == 0x80000003 else NOT_HANDLED
            elif ev.code in (3, 6) and ev.u.hfile:
                K32.CloseHandle(ev.u.hfile)
            if ev.code == 3:
                main = ev.tid
            end = ev.code == 5; code = ev.u.exit if end else None
            K32.ContinueDebugEvent(ev.pid, ev.tid, how)
            if end:
                break
        p.wait()
    res[kind] = dict(code=None if killed else hex(code), av=av, hang=hang, thrown=[x for _, x in thrown])


def once(dom, rmw):
    env = dict(os.environ, ROS_DOMAIN_ID=str(dom), _NO_DEBUG_HEAP="1", **({"RMW_IMPLEMENTATION": rmw} if rmw else {})); K = ("sim", "att", "watch", "w4", "w5", "w6")[:N]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        stop = threading.Event(); res = {}; t = time.time()
        T = [threading.Thread(target=watch, args=(k, env, f"{d}/{k}.txt", stop, res)) for k in K]
        for x in T:
            x.start()
        read = lambda: {k: Path(f"{d}/{k}.txt").read_text(encoding="utf-8", errors="replace").replace(ROOT, "") if Path(f"{d}/{k}.txt").exists() else "" for k in K}      # noqa: E731
        ok = False
        while time.time() - t < WAIT and not ok and not res:
            time.sleep(0.1); L = read(); ok = all("linked" in x for x in L.values())
        sec = time.time() - t; stop.set()
        for x in T:
            x.join()
    return dict(dom=dom, ok=ok, sec=round(sec, 1), av={k: v for k, v in res.items() if v["av"]}, thrown={k: v["thrown"] for k, v in res.items() if v["thrown"]}, **({} if ok else {"code": {k: v["code"] for k, v in res.items()}, "log": L, "hang": {k: v["hang"] for k, v in res.items() if v["hang"]}}))


if __name__ == "__main__":
    out, n, dom, par = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); rmw = sys.argv[5].strip("-") if len(sys.argv) > 5 else ""; fresh = "fresh" in sys.argv
    if out.exists():
        sys.exit(f"{out} はもうある（上書きしない）")
    t0 = time.time()
    with ThreadPoolExecutor(par) as ex:
        R = sum(ex.map(lambda k: [once(dom + k + (i * par if fresh else 0), rmw) for i in range(n // par)], range(par)), [])
    out.write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8"); bad = [r for r in R if not r["ok"]]
    print(f"{rmw or '既定'}: 起動 {len(R)} 失敗 {len(bad)} メモリの違反あり {sum(bool(r['av']) for r in R)} つながるまで 中央 {sorted(r['sec'] for r in R)[len(R) // 2]} s 全体 {time.time() - t0:.0f} s")
    for r in R:
        for k, v in r["av"].items():
            for a in v["av"][-1:]:
                print(r["ok"], k, v["code"], a["code"], "first" if a["first"] else "second", a["target"], *a["thrown"], *a["stack"][:16], sep="\n   ")
