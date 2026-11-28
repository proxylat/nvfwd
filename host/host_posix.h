#ifndef GM_HOST_POSIX_H
#define GM_HOST_POSIX_H

#include "../shim/linux_compat.h"
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <wchar.h>

#define _snprintf snprintf
#define ExitProcess(c) _exit(c)
#define CTRL_C_EVENT 0u
#define CTRL_BREAK_EVENT 1u
#define CTRL_CLOSE_EVENT 2u
#define CTRL_LOGOFF_EVENT 5u
#define CTRL_SHUTDOWN_EVENT 6u

#ifndef SD_BOTH
#define SD_BOTH SHUT_RDWR
#endif
#ifndef ULONG
typedef unsigned long ULONG;
#endif
#ifndef LPVOID
typedef void *LPVOID;
#endif
#ifndef LPTHREAD_START_ROUTINE
typedef DWORD (*LPTHREAD_START_ROUTINE)(LPVOID);
#endif
#ifndef INFINITE
#define INFINITE 0xFFFFFFFFu
#endif
#ifndef WAIT_OBJECT_0
#define WAIT_OBJECT_0 0u
#endif
#ifndef WAIT_TIMEOUT
#define WAIT_TIMEOUT 258u
#endif
typedef DWORD *PDWORD;
typedef unsigned int UINT;
static inline HANDLE CreateEventA(void *sa, BOOL m, BOOL init, const char *n)
{
    (void)sa; (void)m; (void)init; (void)n;
    return NULL;
}
static inline BOOL SetEvent(HANDLE h) { (void)h; return TRUE; }
#ifndef THREAD_PRIORITY_HIGHEST
#define THREAD_PRIORITY_HIGHEST 2
#endif
#ifndef SEM_FAILCRITICALERRORS
#define SEM_FAILCRITICALERRORS 0x0001u
#define SEM_NOGPFAULTERRORBOX  0x0002u
#define SEM_NOOPENFILEERRORBOX 0x8000u
#endif

static inline int WSAStartup(WORD v, WSADATA *d) { (void)v; (void)d; return 0; }
static inline int WSACleanup(void) { return 0; }

typedef struct {
    ULONG len;
    char *buf;
} WSABUF;

static inline int WSASend(SOCKET s, WSABUF *bufs, DWORD cnt, DWORD *sent,
                          DWORD flags, void *ov, void *cb)
{
    struct iovec iov[8];
    DWORD i, n = cnt < 8u ? cnt : 8u;
    ssize_t r;
    (void)flags; (void)ov; (void)cb;
    for (i = 0; i < n; i++) {
        iov[i].iov_base = bufs[i].buf;
        iov[i].iov_len = bufs[i].len;
    }
    r = writev(s, iov, (int)n);
    if (r < 0) return SOCKET_ERROR;
    if (sent) *sent = (DWORD)r;
    return 0;
}

static inline LONG InterlockedIncrement(volatile LONG *p)
{
    return __sync_add_and_fetch(p, 1);
}
static inline LONG InterlockedDecrement(volatile LONG *p)
{
    return __sync_sub_and_fetch(p, 1);
}

typedef struct {
    LPTHREAD_START_ROUTINE fn;
    LPVOID arg;
} gm_pt_wrap_t;

static inline void *gm_pt_entry(void *p)
{
    gm_pt_wrap_t *w = (gm_pt_wrap_t *)p;
    LPTHREAD_START_ROUTINE fn = w->fn;
    LPVOID arg = w->arg;
    free(w);
    fn(arg);
    return NULL;
}

static inline HANDLE CreateThread(void *sa, SIZE_T stk,
                                  LPTHREAD_START_ROUTINE fn, LPVOID arg,
                                  DWORD flags, DWORD *tid)
{
    pthread_t *pt = (pthread_t *)malloc(sizeof(pthread_t));
    gm_pt_wrap_t *w = (gm_pt_wrap_t *)malloc(sizeof(gm_pt_wrap_t));
    (void)sa; (void)stk; (void)flags; (void)tid;
    if (!pt || !w) { free(pt); free(w); return NULL; }
    w->fn = fn;
    w->arg = arg;
    if (pthread_create(pt, NULL, gm_pt_entry, w) != 0) {
        free(pt); free(w); return NULL;
    }
    return (HANDLE)pt;
}

static inline DWORD WaitForSingleObject(HANDLE h, DWORD ms)
{
    pthread_t *pt = (pthread_t *)h;
    (void)ms;
    if (!pt) return 0;
    pthread_join(*pt, NULL);
    return WAIT_OBJECT_0;
}

static inline BOOL CloseHandle(HANDLE h)
{
    if (!h) return TRUE;
    free(h);
    return TRUE;
}

static inline HANDLE GetCurrentThread(void) { return NULL; }
static inline BOOL SetThreadPriority(HANDLE h, int p) { (void)h; (void)p; return TRUE; }
static inline unsigned SetErrorMode(unsigned m) { (void)m; return 0; }
static inline BOOL SetProcessWorkingSetSize(HANDLE h, SIZE_T a, SIZE_T b)
{
    (void)h; (void)a; (void)b; return TRUE;
}
static inline BOOL SetEnvironmentVariableA(const char *k, const char *v)
{
    if (!k) return FALSE;
    return (v ? setenv(k, v, 1) : unsetenv(k)) == 0;
}
static inline BOOL CreateDirectoryA(const char *p, void *sa)
{
    (void)sa;
    return mkdir(p, 0755) == 0 || errno == EEXIST;
}

typedef BOOL (*PHANDLER_ROUTINE)(DWORD);
static PHANDLER_ROUTINE g_posix_ctrl_cb = NULL;
static inline void gm_posix_sig(int sig)
{
    (void)sig;
    if (g_posix_ctrl_cb) g_posix_ctrl_cb(0);
}
static inline BOOL SetConsoleCtrlHandler(PHANDLER_ROUTINE cb, BOOL add)
{
    g_posix_ctrl_cb = add ? cb : NULL;
    signal(SIGINT, add ? gm_posix_sig : SIG_DFL);
    signal(SIGTERM, add ? gm_posix_sig : SIG_DFL);
    signal(SIGPIPE, SIG_IGN);
    return TRUE;
}

static inline HMODULE gm_dlopen_map(const char *n)
{
    const char *m = n;
    if (!n) return NULL;
    if (strcmp(n, "nvcuda.dll") == 0) m = "libcuda.so.1";
    else if (strcmp(n, "nvml.dll") == 0) m = "libnvidia-ml.so.1";
    else if (strcmp(n, "vulkan-1.dll") == 0) m = "libvulkan.so.1";
    else if (strcmp(n, "cublas64_12.dll") == 0) m = "libcublas.so.12";
    else if (strcmp(n, "cublasLt64_12.dll") == 0) m = "libcublasLt.so.12";
    else if (strcmp(n, "cudnn64_9.dll") == 0) m = "libcudnn.so.9";
    else if (strcmp(n, "cudnn_ops64_9.dll") == 0) m = "libcudnn_ops.so.9";
    else if (strcmp(n, "cudnn_cnn64_9.dll") == 0) m = "libcudnn_cnn.so.9";
    return dlopen(m, RTLD_LAZY | RTLD_LOCAL);
}

#define LoadLibraryA(n) gm_dlopen_map(n)
static inline BOOL FreeLibrary(HMODULE h) { return h ? (dlclose(h) == 0) : FALSE; }
static inline HANDLE OpenProcess(DWORD a, BOOL b, DWORD c)
{
    (void)a; (void)b; (void)c; return NULL;
}
#define _stricmp strcasecmp
#define _strnicmp strncasecmp
#define __int64 int64_t
#define _fseeki64 fseeko
#define _ftelli64 ftello
#define FILE_ATTRIBUTE_DIRECTORY 0x10u
#define MOVEFILE_REPLACE_EXISTING 0x1u
static inline BOOL DeleteFileA(const char *p) { return unlink(p) == 0; }
static inline BOOL MoveFileExA(const char *a, const char *b, DWORD f)
{
    (void)f; return rename(a, b) == 0;
}

typedef pthread_cond_t CONDITION_VARIABLE;
static inline void InitializeConditionVariable(CONDITION_VARIABLE *cv)
{
    pthread_cond_init(cv, NULL);
}
static inline void WakeAllConditionVariable(CONDITION_VARIABLE *cv)
{
    pthread_cond_broadcast(cv);
}
static inline BOOL SleepConditionVariableCS(CONDITION_VARIABLE *cv,
                                            CRITICAL_SECTION *cs, DWORD ms)
{
    if (ms == INFINITE)
        return pthread_cond_wait(cv, cs) == 0;
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += ms / 1000u;
    ts.tv_nsec += (long)(ms % 1000u) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec += 1;
        ts.tv_nsec -= 1000000000L;
    }
    return pthread_cond_timedwait(cv, cs, &ts) == 0;
}

#endif
