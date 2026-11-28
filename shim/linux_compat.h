/* Linux compat for the Windows-born shim: Win32 names mapped onto POSIX.
 * Included INSTEAD of <windows.h>/<winsock2.h>/<psapi.h> when _WIN32 is off.
 * Goal: shared logic (forwarding, GEMM, Lt decode) compiles unchanged;
 * only install-mechanism code (DLL patching, Ldr notifications, named
 * pipes) needs #ifdef guards at its own site. */
#ifndef GM_LINUX_COMPAT_H
#define GM_LINUX_COMPAT_H
/* NOTE: compile with -D_GNU_SOURCE (Dl_info, dladdr, RTLD_NOLOAD). */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <errno.h>
#include <unistd.h>
#include <fcntl.h>
#include <pthread.h>
#include <dlfcn.h>
#include <link.h>
#include <time.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <sys/select.h>
#include <netdb.h>
#include <arpa/inet.h>
#include <sys/time.h>

/* ---- keywords / declspec ---- */
#define __declspec(x)
#define NTAPI
#define CALLBACK
#define WINAPI

/* ---- basic types ---- */
typedef uint32_t DWORD;
typedef int32_t LONG;
typedef int BOOL;
typedef uint16_t WORD;
typedef uint8_t BYTE;
typedef void *HANDLE;
typedef void *HMODULE;
typedef void *FARPROC;
typedef void VOID;
typedef void *PVOID;
typedef long long LONG64;
typedef const char *LPCSTR;
typedef char *LPSTR;
typedef const void *LPCVOID;
typedef unsigned long u_long;
typedef long long LONGLONG;
typedef unsigned long long ULONGLONG;
typedef size_t SIZE_T;
typedef long SSIZE_T;
typedef uintptr_t ULONG_PTR;
typedef uintptr_t DWORD_PTR;
typedef uintptr_t UINT_PTR;
#ifndef TRUE
#define TRUE 1
#define FALSE 0
#endif
#define INVALID_HANDLE_VALUE ((void *)-1)
#define INVALID_FILE_ATTRIBUTES ((DWORD)-1)
#define INVALID_SET_FILE_POINTER ((DWORD)-1)
#define MAX_PATH 260

/* ---- file/socket ---- */
typedef int SOCKET;
#define INVALID_SOCKET (-1)
#define SOCKET_ERROR (-1)
#define closesocket close
#define WSAGetLastError() (errno)
#define WSASetLastError(e) ((void)0)
#define WSANOTINITIALISED 10093 /* errno never equals this; latch always runs */
#define WSAEWOULDBLOCK EWOULDBLOCK
#define WSAENOBUFS ENOBUFS
#define MAKEWORD(a, b) (0)
typedef int WSADATA;
typedef int WSAPROTOCOL_INFOA;
#define WSAEnumProtocolsA(a, b, c) (-1)
typedef struct {
    int ai_family_compat;
} WSANAMESPACE_INFOA;
#define FIONBIO 0x5421
static inline int ioctlsocket(int s, long cmd, u_long *nb) {
    int f;
    if (cmd != FIONBIO || !nb) return -1;
    f = fcntl(s, F_GETFL, 0);
    if (f < 0) return -1;
    if (*nb)
        f |= O_NONBLOCK;
    else
        f &= ~O_NONBLOCK;
    return fcntl(s, F_SETFL, f);
}

/* ---- processes/threads ---- */
static inline DWORD GetCurrentProcessId(void) { return (DWORD)getpid(); }
static inline void *GetCurrentProcess(void) { return NULL; }
static inline DWORD GetCurrentThreadId(void) {
    return (DWORD)(uintptr_t)pthread_self();
}
#define Sleep(ms) usleep((useconds_t)(ms) * 1000)
typedef struct {
    DWORD dwNumberOfProcessors;
} SYSTEM_INFO;
static inline void GetSystemInfo(SYSTEM_INFO *si) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    si->dwNumberOfProcessors = (DWORD)(n > 0 ? n : 1);
}

/* ---- time ---- */
static inline DWORD GetTickCount(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (DWORD)(ts.tv_sec * 1000 + ts.tv_nsec / 1000000);
}
typedef struct {
    long long QuadPart;
} LARGE_INTEGER;
static inline int QueryPerformanceCounter(LARGE_INTEGER *li) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    li->QuadPart = (long long)ts.tv_sec * 1000000000LL + ts.tv_nsec;
    return 1;
}
static inline int QueryPerformanceFrequency(LARGE_INTEGER *li) {
    li->QuadPart = 1000000000LL;
    return 1;
}

/* ---- env / files ---- */
static inline DWORD GetEnvironmentVariableA(const char *n, char *v, DWORD s) {
    const char *e = getenv(n);
    size_t l;
    if (!e || s == 0) return 0;
    l = strlen(e);
    if (l >= s) return (DWORD)(l + 1);
    memcpy(v, e, l + 1);
    return (DWORD)l;
}
static inline DWORD GetFileAttributesA(const char *p) {
    return access(p, F_OK) == 0 ? 0 : INVALID_FILE_ATTRIBUTES;
}
static inline DWORD GetLastError(void) { return (DWORD)errno; }
static inline void SetLastError(DWORD e) { errno = (int)e; }
static inline unsigned long long GetTickCount64(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (unsigned long long)ts.tv_sec * 1000ULL + ts.tv_nsec / 1000000ULL;
}
static inline unsigned long long __readgsqword(unsigned long off) {
    unsigned long long v = 0;
    __asm__ volatile("mov %%fs:%c1,%0" : "=r"(v) : "i"(off));
    return v;
}
static inline void *_aligned_malloc(size_t n, size_t a) {
    void *p = NULL;
    if (posix_memalign(&p, a, n) != 0) return NULL;
    return p;
}
#define _aligned_free(p) free(p)

/* ---- locks ---- */
typedef pthread_mutex_t CRITICAL_SECTION;
static inline void InitializeCriticalSection(CRITICAL_SECTION *c) {
    pthread_mutex_init(c, NULL);
}
static inline void DeleteCriticalSection(CRITICAL_SECTION *c) {
    pthread_mutex_destroy(c);
}
static inline void EnterCriticalSection(CRITICAL_SECTION *c) {
    pthread_mutex_lock(c);
}
static inline void LeaveCriticalSection(CRITICAL_SECTION *c) {
    pthread_mutex_unlock(c);
}
typedef pthread_once_t GM_UNUSED_ONCE;
typedef struct {
    pthread_mutex_t m;
    int done;
} INIT_ONCE;
#define INIT_ONCE_STATIC_INIT { PTHREAD_MUTEX_INITIALIZER, 0 }
typedef INIT_ONCE *PINIT_ONCE;
typedef int (*PINIT_ONCE_FN)(PINIT_ONCE, void *, void **);
static inline int InitOnceExecuteOnce(INIT_ONCE *o, PINIT_ONCE_FN cb, void *p,
                                      void **c) {
    int run = 0;
    pthread_mutex_lock(&o->m);
    run = !o->done;
    o->done = 1;
    pthread_mutex_unlock(&o->m);
    if (run) return cb(o, p, c);
    return 1;
}

/* ---- interlocked ---- */
static inline LONG InterlockedCompareExchange(volatile LONG *d, LONG e,
                                              LONG c) {
    LONG old = c;
    __atomic_compare_exchange_n(d, &old, e, 0, __ATOMIC_SEQ_CST,
                                __ATOMIC_SEQ_CST);
    return old;
}
static inline LONG InterlockedExchange(volatile LONG *d, LONG v) {
    return __atomic_exchange_n(d, v, __ATOMIC_SEQ_CST);
}
static inline LONG InterlockedOr(volatile LONG *d, LONG v) {
    return __atomic_fetch_or(d, v, __ATOMIC_SEQ_CST);
}
static inline LONG InterlockedExchangeAdd(volatile LONG *d, LONG v) {
    return __atomic_fetch_add(d, v, __ATOMIC_SEQ_CST);
}
static inline long long InterlockedIncrement64(volatile long long *d) {
    return __atomic_add_fetch(d, 1, __ATOMIC_SEQ_CST) - 1;
}

/* ---- memory query (VirtualQuery over /proc/self/maps) ---- */
#define MEM_COMMIT 0x1000
#define PAGE_NOACCESS 0x01
#define PAGE_READONLY 0x02
#define PAGE_READWRITE 0x04
#define PAGE_WRITECOPY 0x08
#define PAGE_GUARD 0x100
#define PAGE_EXECUTE 0x10
#define PAGE_EXECUTE_READ 0x20
#define PAGE_EXECUTE_READWRITE 0x40
#define PAGE_EXECUTE_WRITECOPY 0x80
typedef struct {
    void *BaseAddress;
    void *AllocationBase;
    DWORD AllocationProtect;
    size_t RegionSize;
    DWORD State;
    DWORD Protect;
    DWORD Type;
} MEMORY_BASIC_INFORMATION;
typedef struct {
    unsigned long long lo, hi;
    DWORD pr;
} gm_vq_reg_t;
#define GM_VQ_MAX 4096
static inline int gm_vq_bsearch(const gm_vq_reg_t *regs, int n,
                                unsigned long long addr) {
    int l = 0, r = n - 1;
    while (l <= r) {
        int m = (l + r) >> 1;
        if (addr < regs[m].lo) r = m - 1;
        else if (addr >= regs[m].hi) l = m + 1;
        else return m;
    }
    return -1;
}
static inline void gm_vq_reload(gm_vq_reg_t *regs, int *n_out) {
    FILE *f = fopen("/proc/self/maps", "r");
    char line[512];
    int n = 0;
    if (!f) { *n_out = 0; return; }
    while (n < GM_VQ_MAX && fgets(line, sizeof line, f)) {
        unsigned long long lo = 0, hi = 0;
        char perms[8] = {0};
        if (sscanf(line, "%llx-%llx %7s", &lo, &hi, perms) != 3) continue;
        DWORD pr = PAGE_NOACCESS;
        int r = perms[0] == 'r', w = perms[1] == 'w', x = perms[2] == 'x';
        if (x)
            pr = w ? PAGE_EXECUTE_READWRITE
                   : (r ? PAGE_EXECUTE_READ : PAGE_EXECUTE);
        else
            pr = w ? PAGE_READWRITE : (r ? PAGE_READONLY : PAGE_NOACCESS);
        regs[n].lo = lo;
        regs[n].hi = hi;
        regs[n].pr = pr;
        n++;
    }
    fclose(f);
    *n_out = n;
}
static inline size_t VirtualQuery(const void *a, MEMORY_BASIC_INFORMATION *mi,
                                  size_t n) {
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static gm_vq_reg_t regs[GM_VQ_MAX];
    static int nregs = 0;
    unsigned long long addr = (unsigned long long)(uintptr_t)a;
    int idx;
    (void)n;
    if (!a || !mi) return 0;
    pthread_mutex_lock(&mu);
    idx = gm_vq_bsearch(regs, nregs, addr);
    if (idx < 0 || regs[idx].pr == PAGE_NOACCESS) {
        gm_vq_reload(regs, &nregs);
        idx = gm_vq_bsearch(regs, nregs, addr);
    }
    if (idx >= 0) {
        mi->BaseAddress = (void *)(uintptr_t)regs[idx].lo;
        mi->AllocationBase = (void *)(uintptr_t)regs[idx].lo;
        mi->AllocationProtect = regs[idx].pr;
        mi->RegionSize = (size_t)(regs[idx].hi - regs[idx].lo);
        mi->State = MEM_COMMIT;
        mi->Protect = regs[idx].pr;
        mi->Type = 0;
    }
    pthread_mutex_unlock(&mu);
    return (idx >= 0) ? sizeof(*mi) : 0;
}
static inline int FlushInstructionCache(void *p, const void *b, size_t n) {
    (void)p;
    __builtin___clear_cache((char *)b, (char *)b + n);
    return 1;
}
/* IsBadReadPtr: page-granular portability via VirtualQuery. */
static inline int IsBadReadPtr(const void *p, size_t n) {
    uintptr_t a = (uintptr_t)p, e = a + n;
    if (!p || n == 0 || e < a) return 1;
    while (a < e) {
        MEMORY_BASIC_INFORMATION mi;
        DWORD pr;
        if (!VirtualQuery((const void *)a, &mi, sizeof mi)) return 1;
        if (mi.State != MEM_COMMIT) return 1;
        pr = mi.Protect & 0xFF;
        if (pr == PAGE_NOACCESS || (mi.Protect & PAGE_GUARD)) return 1;
        a = (uintptr_t)mi.BaseAddress + mi.RegionSize;
    }
    return 0;
}
#include <execinfo.h>
static inline unsigned CaptureStackBackTrace(unsigned long skip,
                                             unsigned long want, void **buf,
                                             unsigned long *hash) {
    int got;
    (void)hash;
    if (!buf || want == 0) return 0;
    got = backtrace(buf, (int)(skip + want) <= 0 ? 1 : (int)(skip + want));
    if (got <= (int)skip) return 0;
    memmove(buf, buf + skip, (size_t)(got - (int)skip) * sizeof(void *));
    return (unsigned)(got - (int)skip);
}
static inline int VirtualProtect(void *a, size_t n, DWORD prot, DWORD *old) {
    (void)a;
    (void)n;
    (void)prot;
    if (old) *old = 0;
    return 1;
}

/* ---- modules (dladdr-backed) ---- */
#define GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS 0x4
#define GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT 0x2
static inline int GetModuleHandleExA(DWORD flags, const char *addr,
                                     HMODULE *phm) {
    Dl_info d;
    (void)flags;
    if (!addr || !phm) return 0;
    if (!dladdr((const void *)addr, &d) || !d.dli_fbase) return 0;
    *phm = (HMODULE)d.dli_fbase;
    return 1;
}
static inline DWORD GetModuleFileNameA(HMODULE hm, char *mn, DWORD n) {
    /* best effort: dladdr needs an address, not a base; walk a few bytes
     * into the mapping until dladdr hits the same object. */
    uintptr_t b = (uintptr_t)hm;
    int i;
    if (!hm || !mn || n == 0) return 0;
    mn[0] = 0;
    for (i = 0; i < 16; i++) {
        Dl_info d;
        if (dladdr((const void *)(b + (uintptr_t)(i * 4096)), &d) &&
            d.dli_fbase == (void *)hm && d.dli_fname) {
            size_t l = strlen(d.dli_fname);
            if (l >= n) l = n - 1;
            memcpy(mn, d.dli_fname, l);
            mn[l] = 0;
            return (DWORD)l;
        }
    }
    return 0;
}
static inline HMODULE gm_dll_load_noload(const char *name) {
    return (HMODULE)dlopen(name, RTLD_LAZY | RTLD_NOLOAD);
}
struct gm_dl_match {
    const char *pfx;
    HMODULE mod;
};
static inline int gm_dl_prefix_cb(struct dl_phdr_info *info, size_t sz,
                                  void *data) {
    struct gm_dl_match *m = (struct gm_dl_match *)data;
    const char *s, *b;
    size_t plen;
    (void)sz;
    if (!info || !info->dlpi_name || !info->dlpi_name[0]) return 0;
    s = info->dlpi_name;
    b = strrchr(s, '/');
    b = b ? b + 1 : s;
    plen = strlen(m->pfx);
    if (strncmp(b, m->pfx, plen) != 0) return 0;
    m->mod = gm_dll_load_noload(s);
    return m->mod ? 1 : 0;
}
static inline HMODULE gm_dl_find_prefix(const char *pfx) {
    struct gm_dl_match m;
    m.pfx = pfx;
    m.mod = NULL;
    dl_iterate_phdr(gm_dl_prefix_cb, &m);
    return m.mod;
}
static inline HMODULE GetModuleHandleA(const char *name) {
    HMODULE h;
    if (!name) return (HMODULE)RTLD_DEFAULT;
    /* Map Windows runtime/BLAS probe names onto loaded ELF objects. */
    if (!strncmp(name, "cublasLt", 8) || !strncmp(name, "libcublasLt", 11))
        return gm_dl_find_prefix("libcublasLt.so");
    if (!strncmp(name, "cublas", 6) || !strncmp(name, "libcublas", 9))
        return gm_dl_find_prefix("libcublas.so");
    if (!strncmp(name, "cudart", 6) || !strncmp(name, "libcudart", 9)) {
        h = gm_dl_find_prefix("libcudart.so");
        if (h) return h;
    }
    if (!strcmp(name, "cudart64_110.dll")) name = "libcudart.so.12";
    else if (!strcmp(name, "cudart64_12.dll")) name = "libcudart.so.12";
    else if (!strcmp(name, "cudart64_11.dll")) name = "libcudart.so.11";
    else if (!strcmp(name, "torch_cuda.dll")) name = "libtorch_cuda.so";
    else if (!strcmp(name, "nvcuda.dll")) name = "libcuda.so.1";
    else if (!strcmp(name, "ntdll.dll"))
        return NULL;
    else if (!strcmp(name, "mkl_rt.2.dll")) name = "libmkl_rt.so.2";
    else if (!strcmp(name, "mkl_rt.dll")) name = "libmkl_rt.so";
    else if (!strcmp(name, "libopenblas.dll")) name = "libopenblas.so";
    h = gm_dll_load_noload(name);
    if (h) return h;
    return (HMODULE)dlopen(name, RTLD_LAZY | RTLD_LOCAL);
}
static inline void *GetProcAddress(HMODULE h, const char *name) {
    if (!name) return NULL;
    if (!h) h = (HMODULE)RTLD_DEFAULT;
    return dlsym(h, name);
}
static inline HMODULE LoadLibraryA(const char *n) {
    if (!n) return NULL;
    return (HMODULE)dlopen(n, RTLD_NOW | RTLD_LOCAL);
}
static inline int EnumProcessModules(void *p, void *m, DWORD cb, DWORD *need) {
    (void)p;
    (void)m;
    (void)cb;
    if (need) *need = 0;
    return 0;
}

#endif /* GM_LINUX_COMPAT_H */
