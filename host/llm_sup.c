#include "llm_sup.h"
#ifndef _WIN32
#include "gguf_plan.h"
#include "mon.h"
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/landlock.h>
#endif

#define hlog(...) do { printf(__VA_ARGS__); fflush(stdout); } while (0)
#define GM_MAX_LLMS 8u

typedef struct {
    int active;
    char name[64];
    char exe[512];
    char args[1536];
    char append_args[512];
    int gpu;
    uint64_t vram_budget;
    int ngl_auto;
    int ngl_override;
    uint64_t max_ram;
    unsigned max_procs;
    unsigned max_temp;
    int use_landlock;
    char env_pass[256];
    char eff_args[1792];
    pid_t pid;
    pthread_t wd_thr;
    int wd_started;
} llm_lx_t;

static llm_lx_t g_lx[GM_MAX_LLMS];
static unsigned g_lx_n = 0;
static volatile int g_lx_stop = 0;

static uint64_t lx_parse_size(const char *s)
{
    char *end = NULL;
    unsigned long long v;
    uint64_t m = 1;
    if (!s || !*s) return 0;
    v = strtoull(s, &end, 10);
    if (end == s) return 0;
    if (*end) {
        char c = *end;
        if (c >= 'a' && c <= 'z') c = (char)(c - ('a' - 'A'));
        if (end[1] != '\0') return 0;
        if (c == 'K') m = 1024ULL;
        else if (c == 'M') m = 1024ULL * 1024ULL;
        else if (c == 'G') m = 1024ULL * 1024ULL * 1024ULL;
        else return 0;
    }
    return (uint64_t)v * m;
}

static void lx_extract_model(const char *args, char *out, size_t cap)
{
    const char *flags[] = {"-m ", "--model ", "--model-path ", "--onnx "};
    unsigned i;
    out[0] = '\0';
    for (i = 0; i < 4; i++) {
        const char *p = strstr(args, flags[i]);
        if (!p) continue;
        p += strlen(flags[i]);
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '"') {
            size_t j = 0; p++;
            while (*p && *p != '"' && j + 1 < cap) out[j++] = *p++;
            out[j] = '\0';
        } else {
            size_t j = 0;
            while (*p && !isspace((unsigned char)*p) && j + 1 < cap) out[j++] = *p++;
            out[j] = '\0';
        }
        return;
    }
}

static void lx_dirname(const char *path, char *out, size_t cap)
{
    const char *sl = strrchr(path, '/');
    if (!sl || sl == path) { snprintf(out, cap, "/"); return; }
    {
        size_t n = (size_t)(sl - path);
        if (n >= cap) n = cap - 1;
        memcpy(out, path, n);
        out[n] = '\0';
    }
}

#ifdef __linux__
static void lx_landlock_add_ro(int rs_fd, const char *path)
{
    int fd;
    struct landlock_path_beneath_attr attr;
    if (!path || !*path) return;
    fd = open(path, O_PATH | O_CLOEXEC);
    if (fd < 0) return;
    memset(&attr, 0, sizeof attr);
    attr.allowed_access = LANDLOCK_ACCESS_FS_EXECUTE |
                          LANDLOCK_ACCESS_FS_READ_FILE |
                          LANDLOCK_ACCESS_FS_READ_DIR;
    attr.parent_fd = fd;
    syscall(SYS_landlock_add_rule, rs_fd, LANDLOCK_RULE_PATH_BENEATH, &attr, 0);
    close(fd);
}

static void lx_apply_landlock(const char *exe_dir, const char *model_path)
{
    struct landlock_ruleset_attr attr;
    int rs_fd;
    memset(&attr, 0, sizeof attr);
    attr.handled_access_fs =
        LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_WRITE_FILE |
        LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR |
        LANDLOCK_ACCESS_FS_REMOVE_DIR | LANDLOCK_ACCESS_FS_REMOVE_FILE |
        LANDLOCK_ACCESS_FS_MAKE_CHAR | LANDLOCK_ACCESS_FS_MAKE_DIR |
        LANDLOCK_ACCESS_FS_MAKE_REG | LANDLOCK_ACCESS_FS_MAKE_SOCK |
        LANDLOCK_ACCESS_FS_MAKE_FIFO | LANDLOCK_ACCESS_FS_MAKE_BLOCK |
        LANDLOCK_ACCESS_FS_MAKE_SYM;
    rs_fd = (int)syscall(SYS_landlock_create_ruleset, &attr, sizeof attr, 0);
    if (rs_fd < 0) return;
    lx_landlock_add_ro(rs_fd, "/usr");
    lx_landlock_add_ro(rs_fd, "/lib");
    lx_landlock_add_ro(rs_fd, "/lib64");
    lx_landlock_add_ro(rs_fd, "/bin");
    lx_landlock_add_ro(rs_fd, "/etc");
    lx_landlock_add_ro(rs_fd, "/dev");
    lx_landlock_add_ro(rs_fd, "/proc");
    lx_landlock_add_ro(rs_fd, "/tmp");
    lx_landlock_add_ro(rs_fd, exe_dir);
    if (model_path && *model_path) lx_landlock_add_ro(rs_fd, model_path);
    syscall(SYS_landlock_restrict_self, rs_fd, 0);
    close(rs_fd);
}
#endif

static int lx_split_args(char *buf, char **argv, int max_args)
{
    int n = 0;
    char *p = buf;
    while (*p && n + 1 < max_args) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;
        if (*p == '"') {
            p++;
            argv[n++] = p;
            while (*p && *p != '"') p++;
            if (*p == '"') *p++ = '\0';
        } else {
            argv[n++] = p;
            while (*p && !isspace((unsigned char)*p)) p++;
            if (*p) *p++ = '\0';
        }
    }
    argv[n] = NULL;
    return n;
}

static int lx_launch(llm_lx_t *inst)
{
    char model_path[512], exe_dir[512], argbuf[2400];
    char *uargv[128], *bargv[192];
    int un = 0, bn = 0, i, use_bwrap;
    pid_t pid;

    snprintf(inst->eff_args, sizeof inst->eff_args, "%s", inst->args);
    if (inst->ngl_auto && inst->vram_budget > 0) {
        gm_gguf_plan_t plan;
        if (gguf_plan_from_args(inst->args, inst->vram_budget, &plan) == 0 &&
            !strstr(inst->args, "-ngl ") && !strstr(inst->args, "--n-gpu-layers")) {
            snprintf(inst->eff_args, sizeof inst->eff_args, "%s -ngl %u",
                     inst->args, plan.ngl);
        }
    }
    if (inst->append_args[0])
        snprintf(argbuf, sizeof argbuf, "%s %s", inst->eff_args, inst->append_args);
    else
        snprintf(argbuf, sizeof argbuf, "%s", inst->eff_args);

    lx_extract_model(inst->eff_args, model_path, sizeof model_path);
    lx_dirname(inst->exe, exe_dir, sizeof exe_dir);
    un = lx_split_args(argbuf, uargv, 120);
    use_bwrap = (!inst->use_landlock && access("/usr/bin/bwrap", X_OK) == 0);

    pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        char cu_env[64], vk_env[64], path_env[256];
        char *envp[16];
        int en = 0;
        prctl(PR_SET_PDEATHSIG, SIGKILL, 0, 0, 0);
        prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
        if (inst->max_ram > 0) {
            struct rlimit rl = { (rlim_t)inst->max_ram, (rlim_t)inst->max_ram };
            setrlimit(RLIMIT_AS, &rl);
        }
        snprintf(path_env, sizeof path_env, "PATH=/usr/local/bin:/usr/bin:/bin");
        snprintf(cu_env, sizeof cu_env, "CUDA_VISIBLE_DEVICES=%d", inst->gpu);
        snprintf(vk_env, sizeof vk_env, "GGML_VK_VISIBLE_DEVICES=%d", inst->gpu);
        envp[en++] = path_env;
        envp[en++] = cu_env;
        envp[en++] = vk_env;
        envp[en] = NULL;

        if (use_bwrap) {
            bargv[bn++] = "/usr/bin/bwrap";
            bargv[bn++] = "--unshare-pid";
            bargv[bn++] = "--unshare-ipc";
            bargv[bn++] = "--unshare-uts";
            bargv[bn++] = "--die-with-parent";
            bargv[bn++] = "--new-session";
            bargv[bn++] = "--proc"; bargv[bn++] = "/proc";
            bargv[bn++] = "--dev";  bargv[bn++] = "/dev";
            bargv[bn++] = "--tmpfs"; bargv[bn++] = "/tmp";
            bargv[bn++] = "--ro-bind"; bargv[bn++] = "/usr"; bargv[bn++] = "/usr";
            bargv[bn++] = "--ro-bind"; bargv[bn++] = "/lib"; bargv[bn++] = "/lib";
            bargv[bn++] = "--ro-bind-try"; bargv[bn++] = "/lib64"; bargv[bn++] = "/lib64";
            bargv[bn++] = "--ro-bind"; bargv[bn++] = "/etc"; bargv[bn++] = "/etc";
            bargv[bn++] = "--ro-bind-try"; bargv[bn++] = "/bin"; bargv[bn++] = "/bin";
            bargv[bn++] = "--dev-bind-try"; bargv[bn++] = "/dev/nvidia0"; bargv[bn++] = "/dev/nvidia0";
            bargv[bn++] = "--dev-bind-try"; bargv[bn++] = "/dev/nvidiactl"; bargv[bn++] = "/dev/nvidiactl";
            bargv[bn++] = "--dev-bind-try"; bargv[bn++] = "/dev/nvidia-uvm"; bargv[bn++] = "/dev/nvidia-uvm";
            bargv[bn++] = "--dev-bind-try"; bargv[bn++] = "/dev/dri"; bargv[bn++] = "/dev/dri";
            bargv[bn++] = "--ro-bind"; bargv[bn++] = exe_dir; bargv[bn++] = exe_dir;
            if (model_path[0]) {
                bargv[bn++] = "--ro-bind"; bargv[bn++] = model_path; bargv[bn++] = model_path;
            }
            bargv[bn++] = "--";
            bargv[bn++] = inst->exe;
            for (i = 0; i < un && bn + 1 < 192; i++) bargv[bn++] = uargv[i];
            bargv[bn] = NULL;
            execve("/usr/bin/bwrap", bargv, envp);
            _exit(127);
        }
#ifdef __linux__
        lx_apply_landlock(exe_dir, model_path);
#endif
        bargv[bn++] = inst->exe;
        for (i = 0; i < un && bn + 1 < 192; i++) bargv[bn++] = uargv[i];
        bargv[bn] = NULL;
        execve(inst->exe, bargv, envp);
        _exit(127);
    }

    inst->pid = pid;
    hlog("llm_sup[%s]: started pid=%d gpu=%d sandbox=%s max_ram=%lluMB\n",
         inst->name, (int)pid, inst->gpu, use_bwrap ? "bwrap" : "landlock",
         (unsigned long long)(inst->max_ram / (1024ULL * 1024ULL)));
    return 0;
}

static void *lx_wd_thr(void *arg)
{
    llm_lx_t *inst = (llm_lx_t *)arg;
    unsigned trips = 0;
    while (!g_lx_stop) {
        int st = 0;
        if (inst->pid > 0 && waitpid(inst->pid, &st, WNOHANG) == inst->pid) {
            inst->pid = 0;
            if (g_lx_stop) break;
            if (++trips >= 3u) {
                hlog("llm_sup[%s]: 3 consecutive crashes, stopping\n", inst->name);
                break;
            }
            sleep(2);
            lx_launch(inst);
        }
        usleep(500000);
    }
    return NULL;
}

int llm_sup_init(int argc, char **argv)
{
    const char *cfg = "nvfwd.toml";
    FILE *fp;
    char line[1024];
    int in_llm = 0, i;
    llm_lx_t *cur = NULL;
    g_lx_n = 0;
    g_lx_stop = 0;
    for (i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--config") == 0) cfg = argv[++i];
    }
    fp = fopen(cfg, "r");
    if (!fp) return 0;
    while (fgets(line, sizeof line, fp)) {
        char *p = line, *eq, *k, *v, *ve;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '\n' || *p == '\r' || !*p) continue;
        if (strncmp(p, "[[llm]]", 7) == 0 || strncmp(p, "[llm]", 5) == 0) {
            if (g_lx_n < GM_MAX_LLMS) {
                cur = &g_lx[g_lx_n++];
                memset(cur, 0, sizeof *cur);
                snprintf(cur->name, sizeof cur->name, "llm-%u", g_lx_n);
                cur->active = 1;
                in_llm = 1;
            } else in_llm = 0;
            continue;
        }
        if (*p == '[') { in_llm = 0; cur = NULL; continue; }
        if (!in_llm || !cur) continue;
        eq = strchr(p, '=');
        if (!eq) continue;
        *eq = '\0';
        k = p; ve = eq;
        while (ve > k && (ve[-1] == ' ' || ve[-1] == '\t')) *--ve = '\0';
        v = eq + 1;
        while (*v == ' ' || *v == '\t') v++;
        ve = v + strlen(v);
        while (ve > v && (ve[-1] == '\n' || ve[-1] == '\r' || ve[-1] == ' ' || ve[-1] == '\t')) *--ve = '\0';
        if (ve - v >= 2 && v[0] == '"' && ve[-1] == '"') { v++; ve[-1] = '\0'; }
        if (strcmp(k, "name") == 0) snprintf(cur->name, sizeof cur->name, "%s", v);
        else if (strcmp(k, "exe") == 0) snprintf(cur->exe, sizeof cur->exe, "%s", v);
        else if (strcmp(k, "args") == 0) snprintf(cur->args, sizeof cur->args, "%s", v);
        else if (strcmp(k, "append_args") == 0) snprintf(cur->append_args, sizeof cur->append_args, "%s", v);
        else if (strcmp(k, "gpu") == 0) cur->gpu = atoi(v);
        else if (strcmp(k, "vram_budget") == 0) cur->vram_budget = lx_parse_size(v);
        else if (strcmp(k, "max_ram") == 0) cur->max_ram = lx_parse_size(v);
        else if (strcmp(k, "max_temp") == 0) cur->max_temp = (unsigned)atoi(v);
        else if (strcmp(k, "ngl") == 0) cur->ngl_auto = (strcmp(v, "auto") == 0);
        else if (strcmp(k, "sandbox_level") == 0) cur->use_landlock = (strcmp(v, "landlock") == 0);
    }
    fclose(fp);
    for (unsigned j = 0; j < g_lx_n; j++) {
        if (!g_lx[j].exe[0]) continue;
        if (lx_launch(&g_lx[j]) == 0 &&
            pthread_create(&g_lx[j].wd_thr, NULL, lx_wd_thr, &g_lx[j]) == 0)
            g_lx[j].wd_started = 1;
    }
    return 0;
}

void llm_sup_fini(void)
{
    unsigned j;
    g_lx_stop = 1;
    for (j = 0; j < g_lx_n; j++) {
        if (g_lx[j].pid > 0) {
            kill(g_lx[j].pid, SIGTERM);
            usleep(100000);
            kill(g_lx[j].pid, SIGKILL);
        }
        if (g_lx[j].wd_started) {
            pthread_join(g_lx[j].wd_thr, NULL);
            g_lx[j].wd_started = 0;
        }
    }
}
#else
#include "gguf_plan.h"
#include "gpu_enum.h"
#include "guard.h"
#include "mon.h"

#include <windows.h>
#include <bcrypt.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef PROC_THREAD_ATTRIBUTE_HANDLE_LIST
#define PROC_THREAD_ATTRIBUTE_HANDLE_LIST 0x00020002u
#endif
#ifndef PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY
#define PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY 0x00020007u
#endif
#ifndef PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES
#define PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES 0x00020009u
#endif
#include <aclapi.h>
#ifndef PROCESS_CREATION_MITIGATION_POLICY_DEP_ENABLE
#define PROCESS_CREATION_MITIGATION_POLICY_DEP_ENABLE 0x01ULL
#endif
#ifndef PROCESS_CREATION_MITIGATION_POLICY_DEP_ATL_THUNK_ENABLE
#define PROCESS_CREATION_MITIGATION_POLICY_DEP_ATL_THUNK_ENABLE 0x02ULL
#endif
#ifndef PROCESS_CREATION_MITIGATION_POLICY_SEHOP_ENABLE
#define PROCESS_CREATION_MITIGATION_POLICY_SEHOP_ENABLE 0x04ULL
#endif
#ifndef PROCESS_CREATION_MITIGATION_POLICY_HEAP_TERMINATE_ALWAYS_ON
#define PROCESS_CREATION_MITIGATION_POLICY_HEAP_TERMINATE_ALWAYS_ON (0x1ULL << 12)
#endif
#ifndef PROCESS_CREATION_MITIGATION_POLICY_BOTTOM_UP_ASLR_ALWAYS_ON
#define PROCESS_CREATION_MITIGATION_POLICY_BOTTOM_UP_ASLR_ALWAYS_ON (0x1ULL << 16)
#endif
#ifndef PROCESS_CREATION_MITIGATION_POLICY_HIGH_ENTROPY_ASLR_ALWAYS_ON
#define PROCESS_CREATION_MITIGATION_POLICY_HIGH_ENTROPY_ASLR_ALWAYS_ON (0x1ULL << 20)
#endif
#ifndef PROCESS_CREATION_MITIGATION_POLICY_STRICT_HANDLE_CHECKS_ALWAYS_ON
#define PROCESS_CREATION_MITIGATION_POLICY_STRICT_HANDLE_CHECKS_ALWAYS_ON (0x1ULL << 24)
#endif
#ifndef PROCESS_CREATION_MITIGATION_POLICY_EXTENSION_POINT_DISABLE_ALWAYS_ON
#define PROCESS_CREATION_MITIGATION_POLICY_EXTENSION_POINT_DISABLE_ALWAYS_ON (0x1ULL << 32)
#endif
#ifndef PROCESS_CREATION_MITIGATION_POLICY_IMAGE_LOAD_NO_REMOTE_ALWAYS_ON
#define PROCESS_CREATION_MITIGATION_POLICY_IMAGE_LOAD_NO_REMOTE_ALWAYS_ON (0x1ULL << 52)
#endif
#ifndef PROCESS_CREATION_MITIGATION_POLICY_IMAGE_LOAD_NO_LOW_LABEL_ALWAYS_ON
#define PROCESS_CREATION_MITIGATION_POLICY_IMAGE_LOAD_NO_LOW_LABEL_ALWAYS_ON (0x1ULL << 56)
#endif
#ifndef PROCESS_CREATION_MITIGATION_POLICY2_CHILD_PROCESS_CREATION_RESTRICTED_ALWAYS_ON
#define PROCESS_CREATION_MITIGATION_POLICY2_CHILD_PROCESS_CREATION_RESTRICTED_ALWAYS_ON (0x1ULL << 24)
#endif

#define hlog(...) do { printf(__VA_ARGS__); fflush(stdout); } while (0)
#define GM_MAX_LLMS 8u
#define HOST_VRAM_RESERVE (512ULL * 1024ULL * 1024ULL)

typedef enum {
    LLM_BE_AUTO = 0,
    LLM_BE_CUDA = 1,
    LLM_BE_VULKAN = 2,
    LLM_BE_CPU = 3
} llm_backend_t;

typedef struct {
    int active;
    char name[64];
    char exe[512];
    char args[1536];
    char append_args[512];
    int gpu;
    llm_backend_t backend;
    uint64_t vram_budget;
    int ngl_auto;
    int ngl_override;
    uint64_t max_ram;
    unsigned max_procs;
    unsigned max_temp;
    unsigned cpu_pct;
    DWORD prio_class;
    int allow_oversubscribe;
    int low_integrity;
    int appcontainer;
    char env_pass[256];

    HANDLE job;
    HANDLE proc;
    DWORD pid;
    HANDLE wd_thr;
    char eff_args[1792];
} llm_inst_t;

static llm_inst_t g_llms[GM_MAX_LLMS];
static unsigned g_llm_n = 0;
static volatile LONG g_stop = 0;

static int has_bad_chars(const char *s)
{
    for (; *s; s++) {
        if (*s == '"' || *s == '&' || *s == '|' || *s == ';' ||
            *s == '<' || *s == '>' || *s == '\n' || *s == '\r')
            return 1;
    }
    return 0;
}

static uint64_t parse_size(const char *s)
{
    char *end = NULL;
    unsigned long long v;
    uint64_t m = 1;
    if (!s || !*s) return 0;
    v = strtoull(s, &end, 10);
    if (end == s) return 0;
    if (*end) {
        char c = *end;
        if (c >= 'a' && c <= 'z') c = (char)(c - ('a' - 'A'));
        if (end[1] != '\0') return 0;
        if (c == 'K') m = 1024ULL;
        else if (c == 'M') m = 1024ULL * 1024ULL;
        else if (c == 'G') m = 1024ULL * 1024ULL * 1024ULL;
        else return 0;
    }
    return (uint64_t)v * m;
}

static int parse_bool(const char *s)
{
    return (_stricmp(s, "true") == 0 || strcmp(s, "1") == 0);
}

static llm_backend_t parse_backend(const char *s)
{
    if (_stricmp(s, "cuda") == 0) return LLM_BE_CUDA;
    if (_stricmp(s, "vulkan") == 0 || _stricmp(s, "vk") == 0) return LLM_BE_VULKAN;
    if (_stricmp(s, "cpu") == 0) return LLM_BE_CPU;
    return LLM_BE_AUTO;
}

static DWORD parse_prio(const char *s)
{
    if (_stricmp(s, "high") == 0) return HIGH_PRIORITY_CLASS;
    if (_stricmp(s, "above_normal") == 0) return ABOVE_NORMAL_PRIORITY_CLASS;
    if (_stricmp(s, "below_normal") == 0) return BELOW_NORMAL_PRIORITY_CLASS;
    if (_stricmp(s, "low") == 0 || _stricmp(s, "idle") == 0)
        return IDLE_PRIORITY_CLASS;
    return NORMAL_PRIORITY_CLASS;
}

static HANDLE make_sandbox_token(int low_integrity)
{
    HANDLE cur = NULL, rtok = NULL;
    BYTE admin_sid_buf[SECURITY_MAX_SID_SIZE];
    DWORD admin_sid_sz = sizeof(admin_sid_buf);
    SID_AND_ATTRIBUTES disable_sids[1];
    DWORD disable_cnt = 0;

    if (!OpenProcessToken(GetCurrentProcess(),
                          TOKEN_DUPLICATE | TOKEN_ASSIGN_PRIMARY |
                          TOKEN_QUERY | TOKEN_ADJUST_DEFAULT, &cur))
        return NULL;

    if (CreateWellKnownSid(WinBuiltinAdministratorsSid, NULL,
                           admin_sid_buf, &admin_sid_sz)) {
        disable_sids[0].Sid = admin_sid_buf;
        disable_sids[0].Attributes = 0;
        disable_cnt = 1;
    }

    if (!CreateRestrictedToken(cur, DISABLE_MAX_PRIVILEGE | SANDBOX_INERT,
                               disable_cnt, disable_cnt ? disable_sids : NULL,
                               0, NULL, 0, NULL, &rtok)) {
        CloseHandle(cur);
        return NULL;
    }
    CloseHandle(cur);

    if (low_integrity) {
        SID_IDENTIFIER_AUTHORITY ml_auth = SECURITY_MANDATORY_LABEL_AUTHORITY;
        PSID low_sid = NULL;
        TOKEN_MANDATORY_LABEL tml;
        if (AllocateAndInitializeSid(&ml_auth, 1, SECURITY_MANDATORY_LOW_RID,
                                     0, 0, 0, 0, 0, 0, 0, &low_sid)) {
            memset(&tml, 0, sizeof tml);
            tml.Label.Attributes = SE_GROUP_INTEGRITY;
            tml.Label.Sid = low_sid;
            if (!SetTokenInformation(rtok, TokenIntegrityLevel, &tml,
                                     (DWORD)(sizeof(tml) + GetLengthSid(low_sid)))) {
                hlog("llm_sup: SetTokenInformation(LowIntegrity) failed err=%lu\n",
                     (unsigned long)GetLastError());
                FreeSid(low_sid);
                CloseHandle(rtok);
                return NULL;
            }
            FreeSid(low_sid);
        } else {
            CloseHandle(rtok);
            return NULL;
        }
    }
    return rtok;
}

static PSID make_appcontainer_sid(const char *inst_name)
{
    typedef HRESULT (WINAPI *pfn_derive_ac_t)(PCWSTR, PSID *);
    HMODULE uenv = LoadLibraryA("userenv.dll");
    pfn_derive_ac_t p_derive;
    wchar_t wname[128];
    PSID sid = NULL;
    if (!uenv) return NULL;
    p_derive = (pfn_derive_ac_t)(void *)GetProcAddress(uenv, "DeriveAppContainerSidFromAppContainerName");
    if (!p_derive) return NULL;
    swprintf(wname, 128, L"nvFwd.LLM.%hs", inst_name && *inst_name ? inst_name : "default");
    if (FAILED(p_derive(wname, &sid))) return NULL;
    return sid;
}

static HANDLE make_appcontainer_token(PSECURITY_CAPABILITIES sc)
{
    typedef BOOL (WINAPI *pfn_create_ac_tok_t)(HANDLE, PSECURITY_CAPABILITIES, PHANDLE);
    HMODULE kb = GetModuleHandleA("kernelbase.dll");
    pfn_create_ac_tok_t p_create_tok;
    HANDLE ac_tok = NULL;
    LUID luid;
    TOKEN_PRIVILEGES tp;
    if (!kb) kb = LoadLibraryA("kernelbase.dll");
    if (!kb) return NULL;
    p_create_tok = (pfn_create_ac_tok_t)(void *)GetProcAddress(kb, "CreateAppContainerToken");
    if (!p_create_tok) return NULL;
    if (!p_create_tok(NULL, sc, &ac_tok)) {
        hlog("llm_sup: CreateAppContainerToken failed err=%lu\n",
             (unsigned long)GetLastError());
        return NULL;
    }
    if (LookupPrivilegeValueA(NULL, SE_CHANGE_NOTIFY_NAME, &luid)) {
        tp.PrivilegeCount = 1;
        tp.Privileges[0].Luid = luid;
        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        AdjustTokenPrivileges(ac_tok, FALSE, &tp, 0, NULL, NULL);
    }
    return ac_tok;
}

static void grant_ac_read_acl(const char *path, PSID sid)
{
    PACL old_dacl = NULL, new_dacl = NULL;
    PSECURITY_DESCRIPTOR sd = NULL;
    EXPLICIT_ACCESSA ea;
    if (!path || !*path || !sid) return;
    if (GetNamedSecurityInfoA(path, SE_FILE_OBJECT, DACL_SECURITY_INFORMATION,
                              NULL, NULL, &old_dacl, NULL, &sd) != ERROR_SUCCESS)
        return;
    memset(&ea, 0, sizeof ea);
    ea.grfAccessPermissions = FILE_GENERIC_READ | FILE_GENERIC_EXECUTE;
    ea.grfAccessMode = GRANT_ACCESS;
    ea.grfInheritance = SUB_CONTAINERS_AND_OBJECTS_INHERIT;
    ea.Trustee.TrusteeForm = TRUSTEE_IS_SID;
    ea.Trustee.TrusteeType = TRUSTEE_IS_WELL_KNOWN_GROUP;
    ea.Trustee.ptstrName = (LPSTR)sid;
    if (SetEntriesInAclA(1, &ea, old_dacl, &new_dacl) == ERROR_SUCCESS) {
        SetNamedSecurityInfoA((LPSTR)path, SE_FILE_OBJECT, DACL_SECURITY_INFORMATION,
                              NULL, NULL, new_dacl, NULL);
        LocalFree(new_dacl);
    }
    if (sd) LocalFree(sd);
}

static HANDLE make_job(uint64_t max_ram, unsigned max_procs, unsigned cpu_pct)
{
    HANDLE j = CreateJobObjectW(NULL, NULL);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION ex;
    JOBOBJECT_BASIC_UI_RESTRICTIONS ui;
    if (!j) return NULL;
    memset(&ex, 0, sizeof ex);
    ex.BasicLimitInformation.LimitFlags =
        JOB_OBJECT_LIMIT_ACTIVE_PROCESS |
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE |
        JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION |
        JOB_OBJECT_LIMIT_JOB_MEMORY;
    ex.BasicLimitInformation.ActiveProcessLimit = max_procs ? max_procs : 1;
    ex.JobMemoryLimit = (SIZE_T)max_ram;
    if (!SetInformationJobObject(j, JobObjectExtendedLimitInformation,
                                 &ex, sizeof ex)) {
        CloseHandle(j);
        return NULL;
    }
    if (cpu_pct > 0 && cpu_pct < 100) {
        JOBOBJECT_CPU_RATE_CONTROL_INFORMATION cr;
        memset(&cr, 0, sizeof cr);
        cr.ControlFlags = JOB_OBJECT_CPU_RATE_CONTROL_ENABLE |
                          JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP;
        cr.CpuRate = cpu_pct * 100u;
        if (!SetInformationJobObject(j, JobObjectCpuRateControlInformation,
                                     &cr, sizeof cr)) {
            hlog("llm_sup: SetInformationJobObject(CpuRate=%u%%) failed err=%lu\n",
                 cpu_pct, (unsigned long)GetLastError());
        }
    }
    memset(&ui, 0, sizeof ui);
    ui.UIRestrictionsClass =
        JOB_OBJECT_UILIMIT_READCLIPBOARD |
        JOB_OBJECT_UILIMIT_WRITECLIPBOARD |
        JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS |
        JOB_OBJECT_UILIMIT_DISPLAYSETTINGS |
        JOB_OBJECT_UILIMIT_GLOBALATOMS |
        JOB_OBJECT_UILIMIT_DESKTOP |
        JOB_OBJECT_UILIMIT_EXITWINDOWS |
        JOB_OBJECT_UILIMIT_HANDLES;
    if (!SetInformationJobObject(j, JobObjectBasicUIRestrictions, &ui, sizeof ui)) {
        CloseHandle(j);
        return NULL;
    }
    return j;
}

static int env_key_allowed(const char *entry, const char *extra_csv)
{
    static const char *const k_allow[] = {
        "SystemRoot", "SystemDrive", "WINDIR", "PATH",
        "TEMP", "TMP", "CUDA_PATH", "CUDA_CACHE_MAXSIZE",
        "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
        "PROCESSOR_IDENTIFIER", "PROCESSOR_LEVEL", "PROCESSOR_REVISION",
        NULL
    };
    const char *eq = strchr(entry, '=');
    size_t klen;
    int i;
    if (!eq || eq == entry) return 0;
    klen = (size_t)(eq - entry);
    for (i = 0; k_allow[i]; i++) {
        if (strlen(k_allow[i]) == klen && _strnicmp(entry, k_allow[i], klen) == 0)
            return 1;
    }
    if (extra_csv && extra_csv[0]) {
        const char *p = extra_csv;
        while (*p) {
            const char *c;
            size_t tlen;
            while (*p == ' ' || *p == ',') p++;
            if (!*p) break;
            c = strchr(p, ',');
            tlen = c ? (size_t)(c - p) : strlen(p);
            while (tlen > 0 && p[tlen - 1] == ' ') tlen--;
            if (tlen == klen && _strnicmp(entry, p, klen) == 0) return 1;
            if (!c) break;
            p = c + 1;
        }
    }
    return 0;
}

static char *build_child_env(const llm_inst_t *inst)
{
    LPCH base = GetEnvironmentStringsA();
    const gm_gpu_info_t *gi = (inst->gpu >= 0) ? gpu_enum_get(inst->gpu) : NULL;
    llm_backend_t be = inst->backend;
    char cu_var[48], vk_var[48];
    size_t total = 0, cu_len, vk_len;
    char *blk, *dst;
    const char *p;

    if (be == LLM_BE_AUTO) {
        if (inst->gpu < 0) be = LLM_BE_CPU;
        else if (gi && gi->cuda_idx >= 0) be = LLM_BE_CUDA;
        else be = LLM_BE_VULKAN;
    }

    if (be == LLM_BE_CPU || inst->gpu < 0) {
        snprintf(cu_var, sizeof cu_var, "CUDA_VISIBLE_DEVICES=-1");
        snprintf(vk_var, sizeof vk_var, "GGML_VK_VISIBLE_DEVICES=-1");
    } else if (be == LLM_BE_CUDA) {
        int cidx = gi && gi->cuda_idx >= 0 ? gi->cuda_idx : inst->gpu;
        snprintf(cu_var, sizeof cu_var, "CUDA_VISIBLE_DEVICES=%d", cidx);
        snprintf(vk_var, sizeof vk_var, "GGML_VK_VISIBLE_DEVICES=-1");
    } else {
        int vidx = gi && gi->vk_idx >= 0 ? gi->vk_idx : inst->gpu;
        snprintf(cu_var, sizeof cu_var, "CUDA_VISIBLE_DEVICES=-1");
        snprintf(vk_var, sizeof vk_var, "GGML_VK_VISIBLE_DEVICES=%d", vidx);
    }

    cu_len = strlen(cu_var) + 1;
    vk_len = strlen(vk_var) + 1;
    if (base) {
        for (p = base; *p; p += strlen(p) + 1) {
            if (!env_key_allowed(p, inst->env_pass)) continue;
            total += strlen(p) + 1;
        }
    }
    blk = (char *)malloc(total + cu_len + vk_len + 2);
    if (!blk) {
        if (base) FreeEnvironmentStringsA(base);
        return NULL;
    }
    dst = blk;
    if (base) {
        for (p = base; *p; p += strlen(p) + 1) {
            size_t l = strlen(p) + 1;
            if (!env_key_allowed(p, inst->env_pass)) continue;
            memcpy(dst, p, l);
            dst += l;
        }
        FreeEnvironmentStringsA(base);
    }
    memcpy(dst, cu_var, cu_len); dst += cu_len;
    memcpy(dst, vk_var, vk_len); dst += vk_len;
    *dst = '\0';
    return blk;
}

static void build_effective_args(llm_inst_t *inst)
{
    int ngl = inst->ngl_override;
    if (inst->ngl_auto && inst->vram_budget > 0) {
        gm_gguf_plan_t plan;
        if (gguf_plan_from_args(inst->args, inst->vram_budget, &plan) == 0) {
            ngl = (int)plan.ngl;
            hlog("llm_sup[%s]: gpu=%d budget=%lluMB -> auto ngl=%u/%u "
                 "(est vram=%lluMB, ram_offload=%lluMB)\n",
                 inst->name, inst->gpu,
                 (unsigned long long)(inst->vram_budget / (1024ULL * 1024ULL)),
                 plan.ngl, plan.n_layers,
                 (unsigned long long)(plan.est_vram_bytes / (1024ULL * 1024ULL)),
                 (unsigned long long)(plan.est_ram_bytes / (1024ULL * 1024ULL)));
        } else {
            hlog("llm_sup[%s]: model inspect failed, using args as-is\n",
                 inst->name);
        }
    }
    if (ngl >= 0 && strstr(inst->args, "-ngl ") == NULL &&
        strstr(inst->args, "--n-gpu-layers") == NULL) {
        snprintf(inst->eff_args, sizeof inst->eff_args, "%s -ngl %d",
                 inst->args, ngl);
    } else {
        snprintf(inst->eff_args, sizeof inst->eff_args, "%s", inst->args);
    }
}

static int spawn_inst(llm_inst_t *inst)
{
    char cmd[2560];
    HANDLE tok = NULL;
    STARTUPINFOEXA si;
    PROCESS_INFORMATION pi;
    LPPROC_THREAD_ATTRIBUTE_LIST attrs = NULL;
    SIZE_T attr_sz = 0;
    HANDLE inh_handles[2];
    DWORD inh_cnt = 0;
    DWORD64 mit_pol[2];
    DWORD mit_len;
    HANDLE h_out, h_err;
    char *env_blk = NULL;
    DWORD cflags;
    int n;

    build_effective_args(inst);
    if (inst->append_args[0]) {
        n = snprintf(cmd, sizeof cmd, "\"%s\" %s %s",
                     inst->exe, inst->eff_args, inst->append_args);
    } else {
        n = snprintf(cmd, sizeof cmd, "\"%s\" %s", inst->exe, inst->eff_args);
    }
    if (n <= 0 || (size_t)n >= sizeof cmd) return -1;

    PSID ac_sid = NULL, net_cap_sid = NULL;
    SID_AND_ATTRIBUTES net_cap;
    SECURITY_CAPABILITIES sc;
    DWORD attr_cnt;
    int used_ac = 0;

    if (inst->appcontainer) {
        ac_sid = make_appcontainer_sid(inst->name);
        if (ac_sid) {
            SID_IDENTIFIER_AUTHORITY app_auth = {{0, 0, 0, 0, 0, 15}};
            char exe_dir[512];
            const char *sl = strrchr(inst->exe, '\\');
            if (sl && (size_t)(sl - inst->exe) < sizeof exe_dir) {
                memcpy(exe_dir, inst->exe, (size_t)(sl - inst->exe));
                exe_dir[sl - inst->exe] = '\0';
                grant_ac_read_acl(exe_dir, ac_sid);
            }
            {
                const char *mp = strstr(inst->eff_args, "-m ");
                if (!mp) mp = strstr(inst->eff_args, "--model ");
                if (mp) {
                    char mpath[512];
                    size_t ml = 0;
                    mp = strchr(mp, ' ');
                    while (mp && *mp == ' ') mp++;
                    if (mp && *mp == '"') {
                        mp++;
                        while (*mp && *mp != '"' && ml + 1 < sizeof mpath) mpath[ml++] = *mp++;
                    } else if (mp) {
                        while (*mp && *mp != ' ' && *mp != '\t' && ml + 1 < sizeof mpath) mpath[ml++] = *mp++;
                    }
                    mpath[ml] = '\0';
                    if (ml > 0) grant_ac_read_acl(mpath, ac_sid);
                }
            }
            AllocateAndInitializeSid(&app_auth, 2, 3, 3, 0, 0, 0, 0, 0, 0, &net_cap_sid);
            memset(&net_cap, 0, sizeof net_cap);
            net_cap.Sid = net_cap_sid;
            net_cap.Attributes = SE_GROUP_ENABLED;
            memset(&sc, 0, sizeof sc);
            sc.AppContainerSid = ac_sid;
            sc.Capabilities = net_cap_sid ? &net_cap : NULL;
            sc.CapabilityCount = net_cap_sid ? 1u : 0u;
            tok = make_appcontainer_token(&sc);
            if (tok) used_ac = 1;
        }
        if (!used_ac) {
            hlog("llm_sup[%s]: AppContainer unavailable, falling back to Low Integrity\n",
                 inst->name);
        }
    }
    if (!tok) {
        tok = make_sandbox_token(inst->low_integrity);
        if (!tok) {
            hlog("llm_sup[%s]: make_sandbox_token failed err=%lu\n",
                 inst->name, (unsigned long)GetLastError());
            if (net_cap_sid) FreeSid(net_cap_sid);
            if (ac_sid) FreeSid(ac_sid);
            return -1;
        }
    }
    env_blk = build_child_env(inst);
    h_out = GetStdHandle(STD_OUTPUT_HANDLE);
    h_err = GetStdHandle(STD_ERROR_HANDLE);
    if (h_out && h_out != INVALID_HANDLE_VALUE) inh_handles[inh_cnt++] = h_out;
    if (h_err && h_err != INVALID_HANDLE_VALUE && h_err != h_out)
        inh_handles[inh_cnt++] = h_err;

    mit_pol[0] =
        PROCESS_CREATION_MITIGATION_POLICY_DEP_ENABLE |
        PROCESS_CREATION_MITIGATION_POLICY_DEP_ATL_THUNK_ENABLE |
        PROCESS_CREATION_MITIGATION_POLICY_SEHOP_ENABLE |
        PROCESS_CREATION_MITIGATION_POLICY_HEAP_TERMINATE_ALWAYS_ON |
        PROCESS_CREATION_MITIGATION_POLICY_BOTTOM_UP_ASLR_ALWAYS_ON |
        PROCESS_CREATION_MITIGATION_POLICY_HIGH_ENTROPY_ASLR_ALWAYS_ON |
        PROCESS_CREATION_MITIGATION_POLICY_STRICT_HANDLE_CHECKS_ALWAYS_ON |
        PROCESS_CREATION_MITIGATION_POLICY_EXTENSION_POINT_DISABLE_ALWAYS_ON |
        PROCESS_CREATION_MITIGATION_POLICY_IMAGE_LOAD_NO_REMOTE_ALWAYS_ON |
        PROCESS_CREATION_MITIGATION_POLICY_IMAGE_LOAD_NO_LOW_LABEL_ALWAYS_ON;
    mit_pol[1] = (inst->max_procs <= 1u)
        ? PROCESS_CREATION_MITIGATION_POLICY2_CHILD_PROCESS_CREATION_RESTRICTED_ALWAYS_ON
        : 0ULL;
    mit_len = mit_pol[1] ? (DWORD)sizeof(mit_pol) : (DWORD)sizeof(mit_pol[0]);

    memset(&si, 0, sizeof si);
    si.StartupInfo.cb = sizeof si;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = INVALID_HANDLE_VALUE;
    si.StartupInfo.hStdOutput = h_out;
    si.StartupInfo.hStdError = h_err;

    attr_cnt = 1u + (inh_cnt ? 1u : 0u);
    InitializeProcThreadAttributeList(NULL, attr_cnt, 0, &attr_sz);
    if (attr_sz > 0) {
        attrs = (LPPROC_THREAD_ATTRIBUTE_LIST)malloc(attr_sz);
        if (attrs && InitializeProcThreadAttributeList(attrs, attr_cnt, 0, &attr_sz)) {
            if (inh_cnt > 0) {
                UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                          inh_handles, inh_cnt * sizeof(HANDLE), NULL, NULL);
            }
            UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_MITIGATION_POLICY,
                                      mit_pol, mit_len, NULL, NULL);
            si.lpAttributeList = attrs;
        } else {
            free(attrs);
            attrs = NULL;
        }
    }

    memset(&pi, 0, sizeof pi);
    cflags = CREATE_SUSPENDED | CREATE_BREAKAWAY_FROM_JOB | inst->prio_class;
    if (attrs) cflags |= EXTENDED_STARTUPINFO_PRESENT;

    {
        char ac_cwd[512] = "";
        if (used_ac) {
            const char *sl = strrchr(inst->exe, '\\');
            if (sl && (size_t)(sl - inst->exe) < sizeof ac_cwd) {
                memcpy(ac_cwd, inst->exe, (size_t)(sl - inst->exe));
                ac_cwd[sl - inst->exe] = '\0';
            }
        }
        if (!CreateProcessAsUserA(tok, inst->exe, cmd, NULL, NULL,
                                  inh_cnt > 0 ? TRUE : FALSE, cflags,
                                  env_blk, ac_cwd[0] ? ac_cwd : NULL,
                                  &si.StartupInfo, &pi)) {
            hlog("llm_sup[%s]: CreateProcessAsUserA(%s) failed err=%lu\n",
                 inst->name, used_ac ? "AppContainer" : "sandbox",
                 (unsigned long)GetLastError());
            if (attrs) { DeleteProcThreadAttributeList(attrs); free(attrs); }
            free(env_blk);
            if (tok) CloseHandle(tok);
            if (net_cap_sid) FreeSid(net_cap_sid);
            if (ac_sid) FreeSid(ac_sid);
            return -1;
        }
    }
    if (attrs) { DeleteProcThreadAttributeList(attrs); free(attrs); }
    free(env_blk);
    if (tok) CloseHandle(tok);
    if (net_cap_sid) FreeSid(net_cap_sid);
    if (ac_sid) FreeSid(ac_sid);

    if (!AssignProcessToJobObject(inst->job, pi.hProcess)) {
        hlog("llm_sup[%s]: AssignProcessToJobObject failed err=%lu\n",
             inst->name, (unsigned long)GetLastError());
        TerminateProcess(pi.hProcess, 1);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        return -1;
    }
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    inst->proc = pi.hProcess;
    inst->pid = pi.dwProcessId;
    hlog("llm_sup[%s]: started pid=%lu gpu=%d sandbox=%s max_procs=%u max_ram=%lluMB cpu_pct=%u%% max_temp=%uC\n",
         inst->name, (unsigned long)pi.dwProcessId, inst->gpu,
         used_ac ? "appcontainer" : (inst->low_integrity ? "low" : "restricted"),
         inst->max_procs,
         (unsigned long long)(inst->max_ram / (1024ULL * 1024ULL)),
         inst->cpu_pct ? inst->cpu_pct : 100u, inst->max_temp);
    {
        const char *hp = strstr(inst->eff_args, "--host ");
        const char *pp = strstr(inst->eff_args, "--port ");
        char hbuf[64] = "127.0.0.1", pbuf[16] = "8080";
        if (hp) sscanf(hp + 7, "%63s", hbuf);
        if (pp) sscanf(pp + 7, "%15s", pbuf);
        hlog("llm_sup[%s]: endpoint=http://%s:%s/v1\n", inst->name, hbuf, pbuf);
    }
    return 0;
}

static uint64_t query_inst_vram(const llm_inst_t *inst)
{
    const gm_gpu_info_t *gi = (inst->gpu >= 0) ? gpu_enum_get(inst->gpu) : NULL;
    if (!gi) return 0;
    if (gi->cuda_idx >= 0) {
        gm_mon_proc_t procs[64];
        unsigned n = mon_list_procs_dev(gi->cuda_idx, procs, 64), i;
        for (i = 0; i < n; i++) {
            if (procs[i].pid == inst->pid && procs[i].vram_bytes != UINT64_MAX)
                return procs[i].vram_bytes;
        }
    }
    return 0;
}

static DWORD WINAPI llm_wd_proc(LPVOID arg)
{
    llm_inst_t *inst = (llm_inst_t *)arg;
    ULONGLONG trips[3] = {0, 0, 0};
    unsigned trip_i = 0;
    unsigned vram_over_cnt = 0;

    while (!InterlockedCompareExchange(&g_stop, 0, 0)) {
        DWORD wr;
        if (!inst->proc) break;
        wr = WaitForSingleObject(inst->proc, 2000);
        if (InterlockedCompareExchange(&g_stop, 0, 0)) break;

        if (inst->gpu >= 0 && inst->max_temp > 0) {
            const gm_gpu_info_t *gi = gpu_enum_get(inst->gpu);
            if (gi && gi->cuda_idx >= 0) {
                gm_mon_snap_t snap;
                mon_get_snap_dev(gi->cuda_idx, &snap);
                if (snap.avail && snap.valid && snap.temp_c >= inst->max_temp) {
                    hlog("llm_sup[%s]: THERMAL TRIP temp=%uC >= %uC, terminating\n",
                         inst->name, snap.temp_c, inst->max_temp);
                    TerminateProcess(inst->proc, 1);
                    WaitForSingleObject(inst->proc, 3000);
                    wr = WAIT_OBJECT_0;
                }
            }
        }

        if (wr != WAIT_OBJECT_0 && inst->vram_budget > 0 && inst->gpu >= 0) {
            uint64_t used = query_inst_vram(inst);
            uint64_t grace = inst->vram_budget + (64ULL * 1024ULL * 1024ULL);
            if (used > grace) {
                vram_over_cnt++;
                if (vram_over_cnt >= 2) {
                    hlog("llm_sup[%s]: VRAM TRIP used=%lluMB > budget=%lluMB, terminating/restarting\n",
                         inst->name,
                         (unsigned long long)(used / (1024ULL * 1024ULL)),
                         (unsigned long long)(inst->vram_budget / (1024ULL * 1024ULL)));
                    TerminateProcess(inst->proc, 1);
                    WaitForSingleObject(inst->proc, 3000);
                    wr = WAIT_OBJECT_0;
                    vram_over_cnt = 0;
                }
            } else {
                vram_over_cnt = 0;
            }
        }

        if (wr == WAIT_OBJECT_0) {
            ULONGLONG now = GetTickCount64();
            CloseHandle(inst->proc);
            inst->proc = NULL;
            inst->pid = 0;
            trips[trip_i % 3] = now;
            trip_i++;
            if (trip_i >= 3 && (now - trips[trip_i % 3]) < 60000ULL) {
                hlog("llm_sup[%s]: CIRCUIT OPEN (3 trips in 60s), halting LLM\n",
                     inst->name);
                break;
            }
            Sleep(1000);
            if (InterlockedCompareExchange(&g_stop, 0, 0)) break;
            if (spawn_inst(inst) != 0) break;
        }
    }
    return 0;
}

static void init_inst_defaults(llm_inst_t *inst, unsigned idx)
{
    memset(inst, 0, sizeof *inst);
    snprintf(inst->name, sizeof inst->name, "llm-%u", idx);
    inst->gpu = 0;
    inst->backend = LLM_BE_AUTO;
    inst->ngl_override = -1;
    inst->max_ram = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    inst->max_procs = 1;
    inst->max_temp = 83;
    inst->prio_class = NORMAL_PRIORITY_CLASS;
    inst->low_integrity = 1;
}

static void load_llm_toml(const char *path)
{
    FILE *fp = fopen(path, "r");
    char line[2048];
    int cur = -1;
    if (!fp) return;
    while (fgets(line, sizeof line, fp)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '#' || *p == '\n' || *p == '\r' || *p == '\0') continue;
        if (*p == '[') {
            if (strncmp(p, "[[llm]]", 7) == 0 || strncmp(p, "[llm]", 5) == 0) {
                if (g_llm_n < GM_MAX_LLMS) {
                    cur = (int)g_llm_n++;
                    init_inst_defaults(&g_llms[cur], (unsigned)cur);
                    g_llms[cur].active = 1;
                } else {
                    cur = -1;
                }
            } else {
                cur = -1;
            }
            continue;
        }
        if (cur < 0) continue;
        {
            char *eq = strchr(p, '=');
            char *k, *v, *ke, *ve;
            llm_inst_t *inst = &g_llms[cur];
            if (!eq) continue;
            *eq = '\0';
            k = p;
            v = eq + 1;
            ke = k + strlen(k);
            while (ke > k && (ke[-1] == ' ' || ke[-1] == '\t')) *--ke = '\0';
            while (*v == ' ' || *v == '\t') v++;
            if (v[0] != '"') {
                char *hc = strchr(v, '#');
                if (hc) *hc = '\0';
            }
            ve = v + strlen(v);
            while (ve > v && (ve[-1] == '\n' || ve[-1] == '\r' ||
                              ve[-1] == ' ' || ve[-1] == '\t'))
                *--ve = '\0';
            if (ve - v >= 2 && v[0] == '"' && ve[-1] == '"') {
                v++;
                ve[-1] = '\0';
            }
            if (strcmp(k, "name") == 0) snprintf(inst->name, sizeof inst->name, "%s", v);
            else if (strcmp(k, "exe") == 0) snprintf(inst->exe, sizeof inst->exe, "%s", v);
            else if (strcmp(k, "args") == 0) snprintf(inst->args, sizeof inst->args, "%s", v);
            else if (strcmp(k, "append_args") == 0) snprintf(inst->append_args, sizeof inst->append_args, "%s", v);
            else if (strcmp(k, "gpu") == 0) inst->gpu = atoi(v);
            else if (strcmp(k, "backend") == 0) inst->backend = parse_backend(v);
            else if (strcmp(k, "vram_budget") == 0) inst->vram_budget = parse_size(v);
            else if (strcmp(k, "ngl") == 0) {
                if (_stricmp(v, "auto") == 0) inst->ngl_auto = 1;
                else inst->ngl_override = atoi(v);
            }
            else if (strcmp(k, "max_temp") == 0) inst->max_temp = (unsigned)atoi(v);
            else if (strcmp(k, "max_procs") == 0) inst->max_procs = (unsigned)atoi(v);
            else if (strcmp(k, "cpu_pct") == 0) inst->cpu_pct = (unsigned)atoi(v);
            else if (strcmp(k, "priority") == 0) inst->prio_class = parse_prio(v);
            else if (strcmp(k, "allow_oversubscribe") == 0) inst->allow_oversubscribe = parse_bool(v);
            else if (strcmp(k, "sandbox_level") == 0) {
                inst->appcontainer = (_stricmp(v, "appcontainer") == 0);
                inst->low_integrity = (_stricmp(v, "restricted") != 0);
            }
            else if (strcmp(k, "env_pass") == 0) snprintf(inst->env_pass, sizeof inst->env_pass, "%s", v);
            else if (strcmp(k, "max_ram") == 0) {
                uint64_t r = parse_size(v);
                if (r > 0) inst->max_ram = r;
            }
        }
    }
    fclose(fp);
}

static int check_gpu_admission(void)
{
    uint64_t sum_vram[GM_ENUM_MAX_DEVS] = {0};
    int oversub[GM_ENUM_MAX_DEVS] = {0};
    unsigned i;
    for (i = 0; i < g_llm_n; i++) {
        const llm_inst_t *inst = &g_llms[i];
        if (!inst->active || !inst->exe[0] || !inst->args[0]) continue;
        if (inst->gpu >= 0 && (unsigned)inst->gpu < GM_ENUM_MAX_DEVS) {
            sum_vram[inst->gpu] += inst->vram_budget;
            if (inst->allow_oversubscribe) oversub[inst->gpu] = 1;
        }
    }
    for (i = 0; i < GM_ENUM_MAX_DEVS; i++) {
        const gm_gpu_info_t *gi;
        uint64_t avail;
        if (sum_vram[i] == 0 || oversub[i]) continue;
        gi = gpu_enum_get((int)i);
        if (!gi || gi->vram_total == 0) continue;
        avail = (gi->vram_total > HOST_VRAM_RESERVE)
            ? (gi->vram_total - HOST_VRAM_RESERVE) : gi->vram_total;
        if (sum_vram[i] > avail) {
            hlog("llm_sup: ADMISSION REJECTED gpu=%u budget_sum=%lluMB > avail=%lluMB "
                 "(total=%lluMB - 512MB reserve). Set allow_oversubscribe=true to override.\n",
                 i,
                 (unsigned long long)(sum_vram[i] / (1024ULL * 1024ULL)),
                 (unsigned long long)(avail / (1024ULL * 1024ULL)),
                 (unsigned long long)(gi->vram_total / (1024ULL * 1024ULL)));
            return -1;
        }
    }
    return 0;
}

int llm_sup_init(int argc, char **argv)
{
    int i;
    unsigned u;
    const char *cfg_path = g_cfg.cfg_path[0] ? g_cfg.cfg_path : "nvfwd.toml";
    memset(g_llms, 0, sizeof g_llms);
    g_llm_n = 0;
    load_llm_toml(cfg_path);

    if (g_llm_n == 0) {
        init_inst_defaults(&g_llms[0], 0);
    }
    for (i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--llm-exe") == 0 && i + 1 < argc) {
            snprintf(g_llms[0].exe, sizeof g_llms[0].exe, "%s", argv[++i]);
            g_llms[0].active = 1;
            if (i + 1 < argc && argv[i + 1][0] != '-')
                snprintf(g_llms[0].args, sizeof g_llms[0].args, "%s", argv[++i]);
        } else if (strcmp(argv[i], "--llm-args") == 0 && i + 1 < argc) {
            snprintf(g_llms[0].args, sizeof g_llms[0].args, "%s", argv[++i]);
            g_llms[0].active = 1;
        } else if (strcmp(argv[i], "--llm-max-temp") == 0 && i + 1 < argc) {
            g_llms[0].max_temp = (unsigned)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--llm-max-procs") == 0 && i + 1 < argc) {
            g_llms[0].max_procs = (unsigned)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--llm-append-args") == 0 && i + 1 < argc) {
            snprintf(g_llms[0].append_args, sizeof g_llms[0].append_args, "%s", argv[++i]);
        } else if (strcmp(argv[i], "--llm-max-ram") == 0 && i + 1 < argc) {
            uint64_t r = parse_size(argv[++i]);
            if (r > 0) g_llms[0].max_ram = r;
        }
    }
    if (g_llm_n == 0 && g_llms[0].active) g_llm_n = 1;

    if (check_gpu_admission() != 0) return -1;

    for (u = 0; u < g_llm_n; u++) {
        llm_inst_t *inst = &g_llms[u];
        if (!inst->active || !inst->exe[0] || !inst->args[0]) continue;
        if (has_bad_chars(inst->exe) || has_bad_chars(inst->args) ||
            has_bad_chars(inst->append_args)) {
            fprintf(stderr, "llm_sup[%s]: invalid characters in exe/args/append_args\n",
                    inst->name);
            return -1;
        }
        if (inst->max_procs == 0) inst->max_procs = 1;
        inst->job = make_job(inst->max_ram, inst->max_procs, inst->cpu_pct);
        if (!inst->job) {
            hlog("llm_sup[%s]: CreateJobObjectW failed err=%lu\n",
                 inst->name, (unsigned long)GetLastError());
            return -1;
        }
        if (spawn_inst(inst) != 0) {
            CloseHandle(inst->job);
            inst->job = NULL;
            return -1;
        }
        inst->wd_thr = CreateThread(NULL, 0, llm_wd_proc, inst, 0, NULL);
    }
    return 0;
}

void llm_sup_fini(void)
{
    unsigned u;
    InterlockedExchange(&g_stop, 1);
    for (u = 0; u < g_llm_n; u++) {
        llm_inst_t *inst = &g_llms[u];
        if (inst->wd_thr) {
            WaitForSingleObject(inst->wd_thr, 3000);
            CloseHandle(inst->wd_thr);
            inst->wd_thr = NULL;
        }
        if (inst->proc) {
            TerminateProcess(inst->proc, 0);
            WaitForSingleObject(inst->proc, 2000);
            CloseHandle(inst->proc);
            inst->proc = NULL;
        }
        if (inst->job) {
            CloseHandle(inst->job);
            inst->job = NULL;
        }
    }
}

#endif
