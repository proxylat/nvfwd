#include "deps.h"
#ifndef _WIN32
#include <string.h>
static HMODULE try_dl(const char *const *names) {
    for (; *names; names++) {
        HMODULE h = dlopen(*names, RTLD_LAZY | RTLD_LOCAL);
        if (h) return h;
    }
    return NULL;
}
HMODULE deps_load_newest(const char *prefix) {
    static const char *const lt[] = {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so", "/usr/local/cuda/lib64/libcublasLt.so", NULL};
    static const char *const cb[] = {"libcublas.so.13", "libcublas.so.12", "libcublas.so", "/usr/local/cuda/lib64/libcublas.so", NULL};
    static const char *const co[] = {"libcudnn_ops.so.9", "libcudnn_ops.so", NULL};
    static const char *const cc[] = {"libcudnn_cnn.so.9", "libcudnn_cnn.so", NULL};
    static const char *const cd[] = {"libcudnn.so.9", "libcudnn.so", NULL};
    if (!prefix) return NULL;
    if (strncmp(prefix, "cublasLt", 8) == 0) return try_dl(lt);
    if (strncmp(prefix, "cublas", 6) == 0) return try_dl(cb);
    if (strncmp(prefix, "cudnn_ops", 9) == 0) return try_dl(co);
    if (strncmp(prefix, "cudnn_cnn", 9) == 0) return try_dl(cc);
    if (strncmp(prefix, "cudnn", 5) == 0) return try_dl(cd);
    return NULL;
}
int deps_find_newest(const char *prefix, char *out_path, size_t out_cap) {
    (void)prefix; if (out_path && out_cap) out_path[0] = '\0'; return 0;
}
int deps_has_newest(const char *prefix) {
    HMODULE h = deps_load_newest(prefix);
    if (h) { dlclose(h); return 1; }
    return 0;
}
void deps_warn_missing(const char *what) { (void)what; }
#else
#include "log.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DEPS_MAX_DIRS 64
#define DEPS_MAX_CANDS 64

typedef struct {
    char path[MAX_PATH];
} dep_dir_t;

typedef struct {
    dep_dir_t dirs[DEPS_MAX_DIRS];
    unsigned n;
} dep_dlist_t;

typedef struct {
    unsigned ver;
    unsigned prio;
    char name[MAX_PATH];
    char path[MAX_PATH];
} dep_cand_t;

static void dep_trim_slash(char *s)
{
    size_t len = strlen(s);
    while (len > 3 && (s[len - 1] == '\\' || s[len - 1] == '/')) {
        s[--len] = '\0';
    }
}

static int dep_dir_exists(const char *dir)
{
    DWORD attr;
    if (!dir || !*dir) return 0;
    attr = GetFileAttributesA(dir);
    return (attr != INVALID_FILE_ATTRIBUTES &&
            (attr & FILE_ATTRIBUTE_DIRECTORY) != 0);
}

static void dep_add_dir(dep_dlist_t *dl, const char *dir)
{
    char buf[MAX_PATH];
    unsigned i;
    if (!dl || !dir || !*dir || dl->n >= DEPS_MAX_DIRS) return;
    snprintf(buf, sizeof(buf), "%s", dir);
    dep_trim_slash(buf);
    if (!dep_dir_exists(buf)) return;
    for (i = 0; i < dl->n; i++) {
        if (_stricmp(dl->dirs[i].path, buf) == 0) return;
    }
    snprintf(dl->dirs[dl->n].path, sizeof(dl->dirs[dl->n].path), "%s", buf);
    dl->n++;
}

static void dep_add_sub(dep_dlist_t *dl, const char *base, const char *sub)
{
    char buf[MAX_PATH];
    if (!base || !*base || !sub) return;
    if (snprintf(buf, sizeof(buf), "%s\\%s", base, sub) >= (int)sizeof(buf))
        return;
    dep_add_dir(dl, buf);
}

static void dep_add_py_libs(dep_dlist_t *dl, const char *pyroot)
{
    if (!pyroot || !*pyroot) return;
    dep_add_sub(dl, pyroot, "Lib\\site-packages\\torch\\lib");
    dep_add_sub(dl, pyroot, "Lib\\site-packages\\nvidia\\cublas\\bin");
    dep_add_sub(dl, pyroot, "Lib\\site-packages\\nvidia\\cudnn\\bin");
}

static unsigned dep_parse_ver_dir(const char *name)
{
    const char *p = name;
    unsigned v = 0, part = 0, parts = 0;
    if (!name) return 0;
    while (*p && !isdigit((unsigned char)*p)) p++;
    while (*p && parts < 3) {
        if (isdigit((unsigned char)*p)) {
            part = 0;
            while (isdigit((unsigned char)*p)) {
                part = part * 10u + (unsigned)(*p - '0');
                p++;
            }
            v = v * 100u + (part < 100u ? part : 99u);
            parts++;
        } else {
            p++;
        }
    }
    while (parts < 3) {
        v *= 100u;
        parts++;
    }
    return v;
}

static void dep_scan_ver_root(dep_dlist_t *dl, const char *root,
                              const char *pat, int is_py)
{
    typedef struct {
        unsigned ver;
        char full[MAX_PATH];
    } vdir_t;
    vdir_t items[32];
    unsigned cnt = 0, i, j;
    char q[MAX_PATH];
    WIN32_FIND_DATAA fd;
    HANDLE fh;

    if (!root || !*root || !pat) return;
    if (snprintf(q, sizeof(q), "%s\\%s", root, pat) >= (int)sizeof(q)) return;
    fh = FindFirstFileA(q, &fd);
    if (fh == INVALID_HANDLE_VALUE) return;
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) continue;
        if (fd.cFileName[0] == '.') continue;
        if (cnt >= 32) break;
        if (snprintf(items[cnt].full, sizeof(items[cnt].full),
                     "%s\\%s", root, fd.cFileName) >= (int)sizeof(items[0].full))
            continue;
        items[cnt].ver = dep_parse_ver_dir(fd.cFileName);
        cnt++;
    } while (FindNextFileA(fh, &fd));
    FindClose(fh);

    for (i = 0; i < cnt; i++) {
        for (j = i + 1; j < cnt; j++) {
            if (items[j].ver > items[i].ver) {
                vdir_t tmp = items[i];
                items[i] = items[j];
                items[j] = tmp;
            }
        }
    }
    for (i = 0; i < cnt; i++) {
        if (is_py) {
            dep_add_py_libs(dl, items[i].full);
        } else {
            char bin[MAX_PATH];
            dep_add_sub(dl, items[i].full, "bin\\x64");
            dep_add_sub(dl, items[i].full, "bin");
            if (snprintf(bin, sizeof(bin), "%s\\bin", items[i].full) < (int)sizeof(bin)) {
                dep_scan_ver_root(dl, bin, "*", 0);
            }
        }
    }
}

static void dep_add_path_dirs(dep_dlist_t *dl)
{
    char *env_buf;
    DWORD need = GetEnvironmentVariableA("PATH", NULL, 0);
    char *cur;
    if (need == 0) return;
    env_buf = (char *)malloc((size_t)need + 1u);
    if (!env_buf) return;
    if (GetEnvironmentVariableA("PATH", env_buf, need) > 0) {
        cur = env_buf;
        while (cur && *cur) {
            char *sep = strchr(cur, ';');
            if (sep) *sep = '\0';
            if (*cur) {
                char pyexe[MAX_PATH];
                dep_add_dir(dl, cur);
                if (snprintf(pyexe, sizeof(pyexe), "%s\\python.exe", cur) < (int)sizeof(pyexe) &&
                    GetFileAttributesA(pyexe) != INVALID_FILE_ATTRIBUTES) {
                    dep_add_py_libs(dl, cur);
                }
            }
            cur = sep ? (sep + 1) : NULL;
        }
    }
    free(env_buf);
}

static void dep_collect_dirs(dep_dlist_t *dl)
{
    char buf[MAX_PATH];
    DWORD n;
    memset(dl, 0, sizeof(*dl));

    /* 1. Executable directory + PATH */
    n = GetModuleFileNameA(NULL, buf, (DWORD)sizeof(buf));
    if (n > 0 && n < (DWORD)sizeof(buf)) {
        char *sl = strrchr(buf, '\\');
        if (!sl) sl = strrchr(buf, '/');
        if (sl) {
            *sl = '\0';
            dep_add_dir(dl, buf);
        }
    }
    dep_add_path_dirs(dl);

    /* 2. %CUDA_PATH%\bin */
    if (GetEnvironmentVariableA("CUDA_PATH", buf, (DWORD)sizeof(buf)) > 0) {
        dep_add_sub(dl, buf, "bin\\x64");
        dep_add_sub(dl, buf, "bin");
    }

    /* 3. %ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v*\bin (newest first) */
    if (GetEnvironmentVariableA("ProgramFiles", buf, (DWORD)sizeof(buf)) > 0 ||
        GetEnvironmentVariableA("ProgramW6432", buf, (DWORD)sizeof(buf)) > 0) {
        char root[MAX_PATH];
        if (snprintf(root, sizeof(root),
                     "%s\\NVIDIA GPU Computing Toolkit\\CUDA", buf) < (int)sizeof(root))
            dep_scan_ver_root(dl, root, "v*", 0);
        if (snprintf(root, sizeof(root), "%s\\NVIDIA\\CUDNN", buf) < (int)sizeof(root))
            dep_scan_ver_root(dl, root, "v*", 0);
    }

    /* 4. %VIRTUAL_ENV%, %CONDA_PREFIX%, %LOCALAPPDATA%\Programs\Python\Python* */
    if (GetEnvironmentVariableA("VIRTUAL_ENV", buf, (DWORD)sizeof(buf)) > 0)
        dep_add_py_libs(dl, buf);
    if (GetEnvironmentVariableA("CONDA_PREFIX", buf, (DWORD)sizeof(buf)) > 0) {
        dep_add_py_libs(dl, buf);
        dep_add_sub(dl, buf, "Library\\bin");
    }
    if (GetEnvironmentVariableA("LOCALAPPDATA", buf, (DWORD)sizeof(buf)) > 0) {
        char root[MAX_PATH];
        if (snprintf(root, sizeof(root),
                     "%s\\Programs\\Python", buf) < (int)sizeof(root))
            dep_scan_ver_root(dl, root, "Python*", 1);
    }
}

static int dep_parse_dll_ver(const char *fname, const char *prefix,
                             unsigned *out_ver)
{
    size_t plen = strlen(prefix);
    const char *p;
    unsigned v = 0;
    if (!fname || !prefix || _strnicmp(fname, prefix, plen) != 0) return 0;
    p = fname + plen;
    if (!isdigit((unsigned char)*p)) return 0;
    while (isdigit((unsigned char)*p)) {
        v = v * 10u + (unsigned)(*p - '0');
        p++;
    }
    if (_stricmp(p, ".dll") != 0) return 0;
    *out_ver = v;
    return 1;
}

static unsigned dep_gather_cands(const char *prefix, dep_cand_t *cands,
                                 unsigned max_cands)
{
    dep_dlist_t dl;
    unsigned d, cnt = 0, i, j;
    if (!prefix || !*prefix || !cands || max_cands == 0) return 0;
    dep_collect_dirs(&dl);

    for (d = 0; d < dl.n && cnt < max_cands; d++) {
        char pat[MAX_PATH];
        WIN32_FIND_DATAA fd;
        HANDLE fh;
        if (snprintf(pat, sizeof(pat), "%s\\%s*.dll",
                     dl.dirs[d].path, prefix) >= (int)sizeof(pat))
            continue;
        fh = FindFirstFileA(pat, &fd);
        if (fh == INVALID_HANDLE_VALUE) continue;
        do {
            unsigned ver = 0;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
            if (!dep_parse_dll_ver(fd.cFileName, prefix, &ver)) continue;
            if (cnt >= max_cands) break;
            if (snprintf(cands[cnt].path, sizeof(cands[cnt].path),
                         "%s\\%s", dl.dirs[d].path, fd.cFileName) >= (int)sizeof(cands[0].path))
                continue;
            snprintf(cands[cnt].name, sizeof(cands[cnt].name),
                     "%s", fd.cFileName);
            cands[cnt].ver = ver;
            cands[cnt].prio = d;
            cnt++;
        } while (FindNextFileA(fh, &fd));
        FindClose(fh);
    }

    for (i = 0; i < cnt; i++) {
        for (j = i + 1; j < cnt; j++) {
            int better = (cands[j].ver > cands[i].ver) ||
                (cands[j].ver == cands[i].ver && cands[j].prio < cands[i].prio);
            if (better) {
                dep_cand_t tmp = cands[i];
                cands[i] = cands[j];
                cands[j] = tmp;
            }
        }
    }
    return cnt;
}

int deps_find_newest(const char *prefix, char *out_path, size_t out_cap)
{
    dep_cand_t cands[DEPS_MAX_CANDS];
    unsigned cnt = dep_gather_cands(prefix, cands, DEPS_MAX_CANDS);
    if (cnt == 0) return 0;
    if (out_path && out_cap > 0)
        snprintf(out_path, out_cap, "%s", cands[0].path);
    return 1;
}

int deps_has_newest(const char *prefix)
{
    return deps_find_newest(prefix, NULL, 0);
}

HMODULE deps_load_newest(const char *prefix)
{
    dep_cand_t cands[DEPS_MAX_CANDS];
    unsigned cnt = dep_gather_cands(prefix, cands, DEPS_MAX_CANDS);
    unsigned i;
    for (i = 0; i < cnt; i++) {
        HMODULE h = LoadLibraryExA(cands[i].path, NULL,
                                   LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!h) h = LoadLibraryA(cands[i].path);
        if (h) {
            log_msg(LOG_VERBOSE, "[deps] loaded %s (ver=%u)\n",
                    cands[i].name, cands[i].ver);
            return h;
        }
    }
    return NULL;
}

void deps_warn_missing(const char *what)
{
    static volatile LONG g_warn_mask = 0;
    LONG bit = 1;
    if (!what) what = "cuda";
    if (strstr(what, "cudnn")) bit = 4;
    else if (strstr(what, "Lt") || strstr(what, "lt")) bit = 2;
    if (InterlockedOr(&g_warn_mask, bit) & bit) return;

    log_msg(LOG_INFO,
        "[deps] %s DLL not found (searched exe dir, PATH, CUDA_PATH, Toolkit, torch\\lib)\n",
        what);
    log_msg(LOG_INFO,
        "[deps] CUDA Toolkit:  https://developer.nvidia.com/cuda-downloads\n");
    if (bit == 4) {
        log_msg(LOG_INFO,
            "[deps] cuDNN:         https://developer.nvidia.com/cudnn\n");
    }
    log_msg(LOG_INFO,
        "[deps] PyTorch wheel: uv pip install torch --index-url https://download.pytorch.org/whl/cu128\n");
}

#endif
