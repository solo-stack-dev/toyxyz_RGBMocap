"""Cheap desktop-side worker supervision; never loads inference libraries."""
import ctypes
import os
import time
from .compute_policy import memory_pressure_message,idle_timeout


class PerformanceInfo(ctypes.Structure):
    _fields_=[('cb',ctypes.c_ulong),*[(key,ctypes.c_size_t) for key in
        ('CommitTotal','CommitLimit','CommitPeak','PhysicalTotal','PhysicalAvailable','SystemCache',
         'KernelTotal','KernelPaged','KernelNonpaged','PageSize')],
        ('HandleCount',ctypes.c_ulong),('ProcessCount',ctypes.c_ulong),('ThreadCount',ctypes.c_ulong)]


STILL_ACTIVE=259
# A worker normally finishes exiting within a second or two of setting its exit
# status. Measured stuck case (AMD fork, 2026-11-27): a ROCm PyTorch worker
# reported its result, then deadlocked in torch_cpu's static destructors during
# ExitProcess with its exit status already set. It never exits, holds no VRAM,
# taskkill refuses it and the GUI would wait for the 180 s idle stop.
EXIT_GRACE=30.


_kernel=None


def _kernel32():
    """Private kernel32 prototypes; the shared ctypes.windll ones stay untouched."""
    global _kernel
    if _kernel is None:
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        handle=ctypes.c_void_p
        kernel.OpenProcess.restype=handle
        kernel.OpenProcess.argtypes=(ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong)
        kernel.GetExitCodeProcess.argtypes=(handle,ctypes.POINTER(ctypes.c_ulong))
        kernel.WaitForSingleObject.argtypes=(handle,ctypes.c_ulong)
        kernel.TerminateProcess.argtypes=(handle,ctypes.c_uint)
        kernel.CloseHandle.argtypes=(handle,)
        _kernel=kernel
    return _kernel


def exit_status(pid,terminate=False):
    """Exit status of a process that set it but has not ended; else None.

    While a process runs its status reads STILL_ACTIVE, so this returns None
    and touches nothing; it also returns None once the process has gone. With
    terminate=True the process is ended with that same status, checked on the
    same handle, so a reused PID is never terminated and waiting parents
    receive the worker's own exit code.
    """
    if os.name!='nt':return None
    kernel=_kernel32()
    # TERMINATE only when asked; QUERY_LIMITED_INFORMATION | SYNCHRONIZE.
    handle=kernel.OpenProcess((0x0001 if terminate else 0)|0x1000|0x00100000,0,pid)
    if not handle:return None
    try:
        code=ctypes.c_ulong()
        if not kernel.GetExitCodeProcess(handle,ctypes.byref(code)) or code.value==STILL_ACTIVE:return None
        if kernel.WaitForSingleObject(handle,0)==0:return None  # already ended
        if terminate:kernel.TerminateProcess(handle,code.value)
        return code.value
    finally:kernel.CloseHandle(handle)


def commit_headroom():
    if os.name!='nt':return None
    info=PerformanceInfo();info.cb=ctypes.sizeof(info)
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(info),info.cb):return None
    return (info.CommitLimit-info.CommitTotal)*info.PageSize


class ProcessingGuard:
    def __init__(self,pid,now=None,resource_safety=None):
        import psutil
        from .resource_safety import enabled
        self.resource_safety=enabled() if resource_safety is None else bool(resource_safety)
        self.process=psutil.Process(pid)
        self.created=self.process.create_time()
        self.last_output=self.last_cpu_change=time.monotonic() if now is None else now
        self.cpu=0.;self.activity_cpu=0.;self.cpu_samples={};self.low_samples=0
        self.exiting={};self.notes=[]

    def output(self):self.last_output=time.monotonic()

    def take_notes(self):
        notes,self.notes=self.notes,[]
        return notes

    def end_stuck_exit(self,key,pid,now,exiting):
        """Bounded teardown: a worker or descendant that set its exit status
        but stays in ExitProcess is ended after EXIT_GRACE with its own status."""
        if exit_status(pid) is None:return
        first=exiting[key]=self.exiting.get(key,now)
        if now-first<EXIT_GRACE:return
        code=exit_status(pid,terminate=True)
        exiting.pop(key)
        if code is not None:
            self.notes.append(f'Worker process {pid} reported exit code {code} but had not finished exiting after '
                              f'{EXIT_GRACE:.0f} s (stuck in library teardown); it was ended with that exit code.')

    def check(self,now=None):
        import psutil
        now=time.monotonic() if now is None else now
        try:
            if self.process.create_time()!=self.created:return None
            processes=[self.process,*self.process.children(recursive=True)]
            samples={};exiting={}
            for process in processes:
                try:
                    value=process.cpu_times()
                    key=(process.pid,process.create_time())
                    value=value.user+value.system
                    samples[key]=value
                    self.cpu+=max(0.,value-self.cpu_samples.get(key,0.))
                    self.end_stuck_exit(key,process.pid,now,exiting)
                except (psutil.NoSuchProcess,psutil.AccessDenied):pass
            self.cpu_samples=samples;self.exiting=exiting
            if self.cpu>self.activity_cpu+.02:
                self.last_cpu_change=now
                self.activity_cpu=self.cpu
        except psutil.NoSuchProcess:return None
        except psutil.AccessDenied:pass
        if self.resource_safety:
            memory=psutil.virtual_memory();commit=commit_headroom()
            message=memory_pressure_message(memory.available,memory.total,commit)
            low=message is not None
            self.low_samples=self.low_samples+1 if low else 0
            critical=memory.available<256*1024**2 or (commit is not None and commit<256*1024**2)
            if self.low_samples>=2 or critical:return message
        if idle_timeout(self.last_output,self.last_cpu_change,now):
            return 'Processing stopped after 180 seconds without output or CPU activity. The app is still available; retry or use a shorter clip.'
        return None
