"""Choose the AMD Radeon GPU that the pinned ROCm kernels were built for.

This fork runs on AMD GPUs through PyTorch's ROCm build. ROCm numbers every
AMD GPU in the PC, including the integrated Radeon graphics of Ryzen CPUs, and
that is often device 0. The installed kernels cover one GPU target only (see
tools/rocm_lock.py), so work sent to another device fails with
"CUDA error: invalid kernel file".

ensure_visible_device() runs once at launch and before setup checks. It lists
the GPUs in a throwaway process (so HIP is never initialised with the wrong
device in the caller) and sets HIP_VISIBLE_DEVICES to the best match; every
worker process inherits it. A value the user has already set is respected.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

# GPU targets that the locked ROCm device wheels contain kernels for.
SUPPORTED_ARCHES = ('gfx1100',)
VISIBILITY_VARIABLES = ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')

_PROBE = r"""
import json, torch
rows = []
if torch.cuda.is_available() and getattr(torch.version, 'hip', None):
    for index in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(index)
        rows.append(dict(index=index, name=p.name, arch=getattr(p, 'gcnArchName', '').split(':')[0],
                         memory=int(p.total_memory), integrated=bool(getattr(p, 'is_integrated', False))))
print(json.dumps(rows))
"""


def list_devices(python: Path) -> list[dict]:
    env = {k: v for k, v in os.environ.items() if k.upper() not in VISIBILITY_VARIABLES and not k.upper().startswith('PYTHON')}
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    result = subprocess.run([str(python), '-I', '-X', 'utf8', '-c', _PROBE], env=env, capture_output=True,
                            text=True, encoding='utf8', errors='replace', timeout=180, creationflags=flags)
    if result.returncode:
        raise RuntimeError('GPU listing failed: ' + (result.stderr or result.stdout).strip()[-600:])
    return json.loads(result.stdout.strip().splitlines()[-1])


def choose(devices: list[dict]) -> dict | None:
    """Best device: a supported target first, then discrete over integrated, then the most memory."""
    if not devices:
        return None
    return max(devices, key=lambda d: (d['arch'] in SUPPORTED_ARCHES, not d['integrated'], d['memory']))


def ensure_visible_device(root: Path | str, python: Path | str | None = None, quiet: bool = False) -> dict | None:
    # MIOpen's default search picks slow convolution algorithms on first use;
    # FAST measured 27x faster on SAM 2's encoder with outputs equal to 3e-6.
    # Workers inherit this from the launcher. A user's own value is kept.
    os.environ.setdefault('MIOPEN_FIND_MODE', 'FAST')
    if any(os.environ.get(name) for name in VISIBILITY_VARIABLES):
        return None
    root = Path(root)
    python = Path(python) if python else root / 'runtime' / 'python.exe'
    if not python.is_file():
        return None
    try:
        devices = list_devices(python)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        if not quiet:
            print('GPU selection skipped: ' + str(error), flush=True)
        return None
    best = choose(devices)
    if best is None:
        return None
    if best['arch'] not in SUPPORTED_ARCHES and not quiet:
        print('Warning: no %s GPU found. %s (%s) has no kernels in this ROCm build; GPU work will fail.'
              % ('/'.join(SUPPORTED_ARCHES), best['name'], best['arch']), flush=True)
    if len(devices) > 1:
        os.environ['HIP_VISIBLE_DEVICES'] = str(best['index'])
        if not quiet:
            others = ', '.join('%s (%s)' % (d['name'], d['arch']) for d in devices if d is not best)
            print('Using %s (%s) for AI processing; hidden: %s.' % (best['name'], best['arch'], others), flush=True)
    return best


_WIN = None
_fallback_reported = False


def _win():
    """The ctypes types for the DXGI and PDH calls, built once per process.

    ctypes keeps every POINTER() and WINFUNCTYPE() type for the life of the
    process, keyed by the class, so classes defined per call would leak about
    19 KB on each query. Built on first use so the module imports off Windows.
    """
    global _WIN
    if _WIN is None:
        import ctypes
        import ctypes.wintypes as w

        class LUID(ctypes.Structure):
            _fields_ = [('Low', w.DWORD), ('High', w.LONG)]

        class DESC1(ctypes.Structure):
            _fields_ = [('Description', w.WCHAR * 128), ('VendorId', w.UINT), ('DeviceId', w.UINT), ('SubSysId', w.UINT),
                        ('Revision', w.UINT), ('DedicatedVideoMemory', ctypes.c_size_t), ('DedicatedSystemMemory', ctypes.c_size_t),
                        ('SharedSystemMemory', ctypes.c_size_t), ('AdapterLuid', LUID), ('Flags', w.UINT)]

        class GUID(ctypes.Structure):
            _fields_ = [('a', w.DWORD), ('b', w.WORD), ('c', w.WORD), ('d', ctypes.c_ubyte * 8)]

        class VALUE(ctypes.Structure):
            _fields_ = [('CStatus', w.DWORD), ('largeValue', ctypes.c_longlong)]

        class ITEM(ctypes.Structure):
            _fields_ = [('szName', w.LPWSTR), ('FmtValue', VALUE)]

        def prototype(*types):
            return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *types)

        _WIN = SimpleNamespace(
            ctypes=ctypes, w=w, DESC1=DESC1, items=ctypes.POINTER(ITEM),
            vtable=ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)),
            factory1=GUID(0x770aae78, 0xf26f, 0x4dba, (ctypes.c_ubyte * 8)(0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87)),
            # Slots in the IDXGIFactory1 / IDXGIAdapter1 vtables.
            release=(2, prototype()), get_desc1=(10, prototype(ctypes.POINTER(DESC1))),
            enum_adapters1=(12, prototype(w.UINT, ctypes.POINTER(ctypes.c_void_p))))
    return _WIN


def _windows_adapter_usage(name: str, total: int | None = None) -> int:
    """Device-wide dedicated VRAM in use on the adapter called `name`, from the
    Windows GPU performance counters. Raises LookupError, with the reason, when
    it is unavailable or ambiguous.

    The adapter is the one DXGI adapter whose description equals `name`. If
    none does, it is the one AMD adapter whose dedicated memory is within 2% of
    `total`. Two identical GPUs are ambiguous.

    The first call in a process takes about 0.45 s (PdhAddEnglishCounterW
    loads the counter names); later calls take about 1 ms.
    """
    win = _win()
    ctypes, w = win.ctypes, win.w

    def call(obj, method, *args):
        slot, prototype = method
        return prototype(ctypes.cast(obj, win.vtable)[0][slot])(obj, *args)

    factory = ctypes.c_void_p()
    status = ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(win.factory1), ctypes.byref(factory))
    if status:
        raise LookupError('CreateDXGIFactory1 failed (0x%08x)' % (status & 0xffffffff))
    luids, sized = [], []
    try:
        index = 0
        while True:
            adapter = ctypes.c_void_p()
            if call(factory, win.enum_adapters1, index, ctypes.byref(adapter)):
                break  # DXGI_ERROR_NOT_FOUND after the last adapter
            try:
                desc = win.DESC1()
                if not call(adapter, win.get_desc1, ctypes.byref(desc)):
                    luid = 'luid_0x%08x_0x%08x' % (desc.AdapterLuid.High & 0xffffffff, desc.AdapterLuid.Low)
                    if desc.Description.strip() == name.strip():
                        luids.append(luid)
                    elif total and desc.VendorId == 0x1002 and abs(desc.DedicatedVideoMemory - total) <= .02 * total:
                        sized.append(luid)
            finally:
                call(adapter, win.release)
            index += 1
    finally:
        call(factory, win.release)
    luids = luids or sized
    if len(luids) != 1:
        raise LookupError('%d display adapters match "%s"' % (len(luids), name.strip()))

    pdh = ctypes.windll.pdh
    query, counter = w.HANDLE(), w.HANDLE()
    status = pdh.PdhOpenQueryW(None, 0, ctypes.byref(query))
    if status:
        raise LookupError('PdhOpenQueryW failed (0x%08x)' % (status & 0xffffffff))
    try:
        status = (pdh.PdhAddEnglishCounterW(query, r'\GPU Adapter Memory(*)\Dedicated Usage', 0, ctypes.byref(counter))
                  or pdh.PdhCollectQueryData(query))
        if status:
            raise LookupError('the GPU Adapter Memory counter is unavailable (0x%08x)' % (status & 0xffffffff))
        size, count = w.DWORD(0), w.DWORD(0)
        pdh.PdhGetFormattedCounterArrayW(counter, 0x400, ctypes.byref(size), ctypes.byref(count), None)  # PDH_FMT_LARGE
        buffer = (ctypes.c_byte * size.value)()
        status = pdh.PdhGetFormattedCounterArrayW(counter, 0x400, ctypes.byref(size), ctypes.byref(count), buffer) if size.value else 1
        if status:
            raise LookupError('the GPU Adapter Memory counter returned no data (0x%08x)' % (status & 0xffffffff))
        items = ctypes.cast(buffer, win.items)
        # PDH_CSTATUS_VALID_DATA (0) or PDH_CSTATUS_NEW_DATA (1).
        used = [items[i].FmtValue.largeValue for i in range(count.value)
                if items[i].FmtValue.CStatus in (0, 1) and items[i].szName.lower().startswith(luids[0])]
        if not used:
            raise LookupError('the GPU Adapter Memory counter has no entry for "%s"' % name.strip())
        return sum(used)
    finally:
        pdh.PdhCloseQuery(query)


def device_free_memory(free: int, total: int) -> int:
    """Free VRAM on the current GPU across all processes.

    On Windows, ROCm's torch.cuda.mem_get_info() counts only this process's
    allocations (measured: 23.8 of 24 GiB "free" while the adapter had 16.6 GiB in use
    by all processes), so Resource Safety budgets would ignore other apps and workers.
    This takes the smaller of that value and the adapter-wide Windows counter.
    Falls back to `free` unchanged off Windows, on CUDA, or if the query fails;
    a failed query is reported once per process on stderr.
    The result never exceeds `free`, so passing in a value this already
    corrected (as gpu_memory_fraction() may) is safe; it only measures again.
    """
    global _fallback_reported
    torch = sys.modules.get('torch')
    if os.name != 'nt' or torch is None or not getattr(torch.version, 'hip', None):
        return free
    try:
        used = _windows_adapter_usage(torch.cuda.get_device_name(torch.cuda.current_device()), total)
    except Exception as error:  # A best-effort probe must never stop a job; keep ROCm's value.
        if not _fallback_reported:
            _fallback_reported = True
            print('Free VRAM counts this process only; VRAM used by other programs is not seen: %s' % error,
                  file=sys.stderr, flush=True)
        return free
    return max(0, min(free, total - used))


def mem_get_info() -> tuple[int, int]:
    """torch.cuda.mem_get_info() with device-wide free VRAM, as CUDA reports it.

    Use this wherever free VRAM drives a budget, batch or path decision. Call
    it once per stage or batch, not per frame; never on the GUI thread.
    """
    import torch
    free, total = torch.cuda.mem_get_info()
    return device_free_memory(free, total), total


if __name__ == '__main__':
    chosen = ensure_visible_device(Path(__file__).resolve().parents[1], sys.executable)
    print(json.dumps(dict(chosen=chosen, HIP_VISIBLE_DEVICES=os.environ.get('HIP_VISIBLE_DEVICES'))))
