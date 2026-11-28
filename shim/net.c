#include "net.h"

void gm_log(const char *fmt, ...);
#include <stdlib.h>

int net_fail_stage = 0;
int net_fail_wsa = 0;
int net_probe_enum = 0;
int net_probe_v6 = -1;
int net_probe_v6w = 0;
int net_probe_wsa0 = 0;
int net_call_stage = 0;
unsigned long net_call_ms = 0;
int net_call_wsa = 0;
static int use_pipe = 0; // set once pipe transport succeeds; TCP fallback otherwise
static int pipe_dead = 0; // set once the pipe is proven absent; skips 22k+ failed probes
static SOCKET nc_cached = INVALID_SOCKET;
#define NC_POOL_CAP 1024
static SOCKET nc_pool[NC_POOL_CAP];
static int nc_pool_n = 0;

static int sock_alive(SOCKET s) {  u_long nb = 1;
  char pk = 0;
  int pr, pe;
  if (s == INVALID_SOCKET) return 0;
  ioctlsocket(s, FIONBIO, &nb);
  pr = recv(s, &pk, 1, MSG_PEEK);
  pe = (pr == SOCKET_ERROR) ? WSAGetLastError() : 0;
  nb = 0;
  ioctlsocket(s, FIONBIO, &nb);
  return pr > 0 || pe == WSAEWOULDBLOCK;
}
#include "../proto/nvfwd.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <ws2tcpip.h>
#else
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <linux/vm_sockets.h>
#endif

#define CONN_MS 1000 // healthy LAN connects finish in ms; bounds the blackhole case (host-down latch avoids paying this per call)
#define IO_MS_DEFAULT 120000u
#define VMCI_IOCTL_AF 0x81032068u

int net_toml_get(const char *key, char *out, size_t out_sz) {
  const char *paths[3];
  FILE *fp = NULL;
  char line[256];
  size_t klen;
  int i;
  if (!key || !*key || !out || out_sz == 0) return 0;
  klen = strlen(key);
  paths[0] = getenv("GM_CONFIG");
  paths[1] = "nvfwd.toml";
  paths[2] = "nvFwd/nvfwd.toml";
  for (i = 0; i < 3; i++) {
    if (paths[i] && *paths[i]) {
      fp = fopen(paths[i], "r");
      if (fp) break;
    }
  }
  if (!fp) return 0;
  while (fgets(line, sizeof line, fp)) {
    char *p = line, *eq, *v, *end;
    while (*p == ' ' || *p == '\t') p++;
    if (*p == '#' || *p == '[' || *p == '\n' || *p == '\r' || *p == 0) continue;
    if (strncmp(p, key, klen) != 0) continue;
    eq = p + klen;
    while (*eq == ' ' || *eq == '\t') eq++;
    if (*eq != '=') continue;
    v = eq + 1;
    while (*v == ' ' || *v == '\t') v++;
    if (*v == '"' || *v == '\'') {
      char q = *v++;
      end = strchr(v, q);
      if (!end) continue;
      *end = 0;
    } else {
      end = strchr(v, '#');
      if (end) *end = 0;
      end = v + strlen(v);
      while (end > v && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\n' || end[-1] == '\r'))
        *--end = 0;
    }
    if (strlen(v) >= out_sz) continue;
    memcpy(out, v, strlen(v) + 1);
    fclose(fp);
    return 1;
  }
  fclose(fp);
  return 0;
}

static uint32_t net_io_timeout_ms(void) {
  static uint32_t cached_ms = 0;
  char buf[32];
  const char *e;
  long sec = 0;
  if (cached_ms) return cached_ms;
  cached_ms = IO_MS_DEFAULT;
  if (net_toml_get("io_timeout_sec", buf, sizeof buf)) {
    sec = strtol(buf, NULL, 10);
    if (sec > 0 && sec <= 86400) cached_ms = (uint32_t)sec * 1000u;
  }
  e = getenv("GM_IO_TIMEOUT_SEC");
  if (e && *e) {
    sec = strtol(e, NULL, 10);
    if (sec > 0 && sec <= 86400) cached_ms = (uint32_t)sec * 1000u;
  }
  return cached_ms;
}

static const char *vsock_env_cid(void) {
  const char *c = getenv("GPUMIXER_VSOCK_CID");
  if (!c || !*c) c = getenv("NVFWD_VSOCK_CID");
  return (c && *c) ? c : NULL;
}

const char *net_host(void) {
  static char vs_buf[48];
  const char *h = getenv("GPUMIXER_HOST");
  const char *cid;
  /* Server address comes from env/local config only; no default is
   * baked in so no personal infrastructure leaks into the tree. */
  if (h && *h) return h;
#ifdef _WIN32
  {
    static char reg_host[128];
    HKEY hk = NULL;
    DWORD ty = 0, sz = sizeof(reg_host);
    if (RegOpenKeyExA(HKEY_LOCAL_MACHINE, "SOFTWARE\\nvFwd", 0, KEY_READ, &hk) == ERROR_SUCCESS) {
      if (RegQueryValueExA(hk, "Host", NULL, &ty, (LPBYTE)reg_host, &sz) == ERROR_SUCCESS &&
          ty == REG_SZ && reg_host[0]) {
        reg_host[sizeof(reg_host) - 1] = '\0';
        RegCloseKey(hk);
        return reg_host;
      }
      RegCloseKey(hk);
    }
  }
#endif
  cid = vsock_env_cid();
  if (cid && strlen(cid) < 32) {
    snprintf(vs_buf, sizeof vs_buf, "vsock://%s", cid);
    return vs_buf;
  }
  return "127.0.0.1";
}

static int send_all(SOCKET s, const void *b, uint32_t n) {  const char *p = (const char *)b;
  while (n > 0) {
    int r = send(s, p, (int)n, 0);
    if (r <= 0) return -1;
    p += r;
    n -= (uint32_t)r;
  }
  return 0;
}

static int recv_all(SOCKET s, void *b, uint32_t n) {
  char *p = (char *)b;
  while (n > 0) {
    int r = recv(s, p, (int)n, 0);
    if (r <= 0) return -1; // 0 = orderly shutdown
    p += r;
    n -= (uint32_t)r;
  }
  return 0;
}

static void set_io_timeouts(SOCKET s) {
  uint32_t io_ms = net_io_timeout_ms();
#ifdef _WIN32
  u_long t = io_ms;
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&t, sizeof t);
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&t, sizeof t);
#else
  struct timeval tv;
  tv.tv_sec = (long)(io_ms / 1000u);
  tv.tv_usec = (long)((io_ms % 1000u) * 1000u);
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
#endif
}

static SOCKET connect_sa(int fam, int type, int proto,
                         const struct sockaddr *sa, int salen) {
  SOCKET s = socket(fam, type, proto);
  u_long nb = 1;
  struct timeval tv;
  fd_set wf;
  int err = 0;
  int elen = sizeof err;
  if (s == INVALID_SOCKET) {
    net_fail_stage = 3;
    net_fail_wsa = WSAGetLastError();
    return INVALID_SOCKET;
  }
  ioctlsocket(s, FIONBIO, &nb); // 5s budget enforced by select below
#ifdef _WIN32
  if (connect(s, sa, salen) != 0 && WSAGetLastError() != WSAEWOULDBLOCK) {
    net_fail_wsa = WSAGetLastError();
    closesocket(s);
    net_fail_stage = 4;
    return INVALID_SOCKET;
  }
#else
  if (connect(s, sa, (socklen_t)salen) != 0 && errno != EINPROGRESS) {
    net_fail_wsa = errno;
    closesocket(s);
    net_fail_stage = 4;
    return INVALID_SOCKET;
  }
#endif
  FD_ZERO(&wf);
  FD_SET(s, &wf);
  tv.tv_sec = CONN_MS / 1000;
  tv.tv_usec = (CONN_MS % 1000) * 1000;
#ifdef _WIN32
  if (select(0, NULL, &wf, NULL, &tv) <= 0 ||
      getsockopt(s, SOL_SOCKET, SO_ERROR, (char *)&err, &elen) != 0 || err != 0) {
#else
  if (select((int)s + 1, NULL, &wf, NULL, &tv) <= 0 ||
      getsockopt(s, SOL_SOCKET, SO_ERROR, &err, (socklen_t *)&elen) != 0 || err != 0) {
#endif
    net_fail_wsa = (err != 0) ? err : WSAGetLastError();
    closesocket(s);
    net_fail_stage = 5;
    return INVALID_SOCKET;
  }
  nb = 0;
  ioctlsocket(s, FIONBIO, &nb);
  set_io_timeouts(s);
  {
    int bufsz = 4 * 1024 * 1024;
    setsockopt(s, SOL_SOCKET, SO_SNDBUF, (const char *)&bufsz, sizeof bufsz);
    setsockopt(s, SOL_SOCKET, SO_RCVBUF, (const char *)&bufsz, sizeof bufsz);
  }
  if (fam == AF_INET || fam == AF_INET6) {
    int one = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof one);
  }
  return s;
}

static SOCKET connect_hp(const char *host_ip, unsigned port_num) {
  WSADATA w;
  struct addrinfo hints;
  struct addrinfo *ai = NULL, *a;
  char port[8];
  SOCKET s = INVALID_SOCKET;

  net_fail_stage = 0; net_fail_wsa = 0;

  if (!host_ip || !*host_ip) host_ip = net_host();
  // No WSACleanup: sockets outlive any one call while the DLL stays loaded.
#ifdef _WIN32
  if (WSAStartup(MAKEWORD(2, 2), &w) != 0) { net_fail_stage = 1; net_fail_wsa = WSAGetLastError(); return INVALID_SOCKET; }
#else
  (void)w;
#endif

  memset(&hints, 0, sizeof hints);
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;
  snprintf(port, sizeof port, "%u", port_num ? port_num : (unsigned)GPUMIXER_PORT);
  if (getaddrinfo(host_ip, port, &hints, &ai) != 0) { net_fail_stage = 2; net_fail_wsa = WSAGetLastError(); return INVALID_SOCKET; }

  for (a = ai; a; a = a->ai_next) {
    s = connect_sa(a->ai_family, a->ai_socktype, a->ai_protocol,
                   a->ai_addr, (int)a->ai_addrlen);
    if (s != INVALID_SOCKET) break;
  }
  freeaddrinfo(ai);
  if (s == INVALID_SOCKET) {
#ifdef _WIN32
    // Someone (torch/cudart) unbalanced WSACleanup to zero mid-run: re-arm
    // WSA once and retry the whole connect exactly once (depth-guarded).
    // Only for WSA-down signatures (WSAStartup failed, or socket() hit
    // WSANOTINITIALISED); a refused/timed-out connect means WSA works, so
    // retrying would only double the blackhole cost.
    static int nc_depth = 0;
    if (!nc_depth && (net_fail_stage == 1 ||
        (net_fail_stage == 3 && net_fail_wsa == WSANOTINITIALISED))) {
      WSASetLastError(0);
      if (WSAStartup(MAKEWORD(2, 2), &w) == 0) {
      net_probe_wsa0 = WSAGetLastError();
      WSASetLastError(0);
      { DWORD elen = 0;
        int npro = WSAEnumProtocolsA(NULL, NULL, &elen);
        SOCKET p6;
        if (npro == SOCKET_ERROR && WSAGetLastError() == WSAENOBUFS && elen > 0) {
          WSAPROTOCOL_INFOA *pbuf = (WSAPROTOCOL_INFOA *)malloc(elen);
          if (pbuf) {
            int n2 = WSAEnumProtocolsA(NULL, pbuf, &elen);
            net_probe_enum = (n2 == SOCKET_ERROR) ? -(int)WSAGetLastError() : n2;
            free(pbuf);
          } else net_probe_enum = -9999;
        } else net_probe_enum = (npro == SOCKET_ERROR) ? -(int)WSAGetLastError() : npro;
        p6 = socket(AF_INET6, SOCK_STREAM, IPPROTO_TCP);
        if (p6 == INVALID_SOCKET) { net_probe_v6 = 0; net_probe_v6w = WSAGetLastError(); }
        else { net_probe_v6 = 1; net_probe_v6w = 0; closesocket(p6); } }
      nc_depth = 1;
      s = connect_hp(host_ip, port_num);
      nc_depth = 0;
      if (s != INVALID_SOCKET) return s;
      }
    }
#endif
    if (!net_fail_stage) { net_fail_stage = 6; net_fail_wsa = WSAGetLastError(); }
    return INVALID_SOCKET;
  }
  return s;
}

#ifdef _WIN32
static int win_vmci_af(void) {
  typedef int (*vmci_af_fn)(void);
  HMODULE hm = GetModuleHandleA("vmci.dll");
  HANDLE dev;
  DWORD br = 0;
  int af = -1;
  if (!hm) hm = LoadLibraryA("vmci.dll");
  if (hm) {
    vmci_af_fn fn = (vmci_af_fn)(void *)GetProcAddress(hm, "VMCISock_GetAFValue");
    if (fn) af = fn();
  }
  if (af <= 0) {
    dev = CreateFileA("\\\\.\\vmci", GENERIC_READ,
                      FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                      OPEN_EXISTING, 0, NULL);
    if (dev != INVALID_HANDLE_VALUE) {
      if (!DeviceIoControl(dev, VMCI_IOCTL_AF, NULL, 0, &af, sizeof af, &br, NULL))
        af = -1;
      CloseHandle(dev);
    }
  }
  return af > 0 ? af : -1;
}
#endif

static int parse_u32(const char *s, unsigned int *out) {
  char *end = NULL;
  unsigned long v;
  if (!s || *s < '0' || *s > '9') return -1;
  v = strtoul(s, &end, 10);
  if (!end || *end != '\0' || v > 0xfffffffful) return -1;
  *out = (unsigned int)v;
  return 0;
}

static SOCKET connect_vsock(const char *spec) {
  char cid_str[32];
  const char *colon;
  unsigned int cid = 2u, port = (unsigned int)GPUMIXER_PORT;
#ifdef _WIN32
  WSADATA w;
  int af;
  struct {
    unsigned short svm_family;
    unsigned short svm_reserved1;
    unsigned int svm_port;
    unsigned int svm_cid;
    unsigned char svm_zero[4];
  } svm;
#else
  struct sockaddr_vm svm;
#endif
  net_fail_stage = 0; net_fail_wsa = 0;
  if (!spec || !*spec) { net_fail_stage = 7; return INVALID_SOCKET; }
  colon = strchr(spec, ':');
  if (colon) {
    size_t n = (size_t)(colon - spec);
    if (n == 0 || n >= sizeof cid_str || parse_u32(colon + 1, &port) || port == 0) {
      net_fail_stage = 7;
      return INVALID_SOCKET;
    }
    memcpy(cid_str, spec, n);
    cid_str[n] = '\0';
  } else {
    if (strlen(spec) >= sizeof cid_str) { net_fail_stage = 7; return INVALID_SOCKET; }
    memcpy(cid_str, spec, strlen(spec) + 1);
  }
  if (strcmp(cid_str, "host") == 0) cid = 2u;
  else if (parse_u32(cid_str, &cid)) { net_fail_stage = 7; return INVALID_SOCKET; }

#ifdef _WIN32
  if (WSAStartup(MAKEWORD(2, 2), &w) != 0) {
    net_fail_stage = 1;
    net_fail_wsa = WSAGetLastError();
    return INVALID_SOCKET;
  }
  af = win_vmci_af();
  if (af <= 0) { net_fail_stage = 8; return INVALID_SOCKET; }
  memset(&svm, 0, sizeof svm);
  svm.svm_family = (unsigned short)af;
  svm.svm_cid = cid;
  svm.svm_port = port;
  return connect_sa(af, SOCK_STREAM, 0, (const struct sockaddr *)&svm, (int)sizeof svm);
#else
  memset(&svm, 0, sizeof svm);
  svm.svm_family = AF_VSOCK;
  svm.svm_cid = cid;
  svm.svm_port = port;
  return connect_sa(AF_VSOCK, SOCK_STREAM, 0, (const struct sockaddr *)&svm, (int)sizeof svm);
#endif
}

/* dial(address): "host" | "host:port" | ":port" | "vsock://cid[:port]" | NULL/"". */
#ifndef _WIN32
#include <linux/vm_sockets.h>
static SOCKET dial_vsock(unsigned cid, unsigned port) {
  int s = socket(AF_VSOCK, SOCK_STREAM, 0);
  struct sockaddr_vm sa;
  uint64_t vsz = 4ULL * 1024ULL * 1024ULL;
  if (s < 0) return INVALID_SOCKET;
  setsockopt(s, AF_VSOCK, 6 /* SO_VMCI_BUFFER_SIZE */, &vsz, sizeof vsz);
  memset(&sa, 0, sizeof sa);
  sa.svm_family = AF_VSOCK;
  sa.svm_cid = cid;
  sa.svm_port = port;
  if (connect(s, (struct sockaddr *)&sa, sizeof sa) != 0) {
    close(s);
    return INVALID_SOCKET;
  }
  return (SOCKET)s;
}
#endif

SOCKET dial(const char *address) {
#ifndef _WIN32
  {
    const char *ve = getenv("GPUMIXER_VSOCK");
    if ((ve && ve[0] == '1') || (address && strncmp(address, "vsock:", 6) == 0)) {
      unsigned cid = VMADDR_CID_HOST, port = GPUMIXER_PORT;
      const char *p = (address && strncmp(address, "vsock:", 6) == 0) ? address + 6 : NULL;
      if (p && *p) {
        const char *col = strchr(p, ':');
        if (col) {
          if (col > p) cid = (unsigned)strtoul(p, NULL, 10);
          if (col[1]) port = (unsigned)strtoul(col + 1, NULL, 10);
        } else {
          port = (unsigned)strtoul(p, NULL, 10);
        }
      }
      return dial_vsock(cid, port);
    }
  }
#endif
  char host[256];
  const char *colon, *p;
  unsigned long port = GPUMIXER_PORT;
  if (!address || !*address) address = net_host();
  if (strncmp(address, "vsock://", 8) == 0) return connect_vsock(address + 8);
  colon = strrchr(address, ':');
  if (colon) {
    if (!colon[1]) { net_fail_stage = 7; return INVALID_SOCKET; } /* bare ':' */
    for (p = colon + 1; *p; p++)
      if (*p < '0' || *p > '9') break;
    if (*p) { net_fail_stage = 7; return INVALID_SOCKET; }
    port = strtoul(colon + 1, NULL, 10);
    if (port == 0 || port > 65535) { net_fail_stage = 7; return INVALID_SOCKET; }
    if ((size_t)(colon - address) >= sizeof host) { net_fail_stage = 7; return INVALID_SOCKET; }
    memcpy(host, address, (size_t)(colon - address));
    host[colon - address] = 0;
    return connect_hp(*host ? host : NULL, (unsigned)port);
  }
  if (strlen(address) >= sizeof host) { net_fail_stage = 7; return INVALID_SOCKET; }
  return connect_hp(address, (unsigned)port);
}
SOCKET net_connect(const char *host_ip) {
  SOCKET s = INVALID_SOCKET;
  net_fail_stage = 0; net_fail_wsa = 0;
  /* Persistent pipe: one instance per process. Every net_connect used to
   * open a fresh pipe, leaking a pipe + gmproxy relay thread (64MB body)
   * + host TCP conn per op (guest OOM ~105 ops, shim cs=23). */
#ifdef _WIN32
  if (use_pipe && nc_cached != INVALID_SOCKET) return nc_cached;
  /* Pipe first: immune to the in-process socket() killer (10093).
     gmproxy.exe (separate healthy process) bridges to host TCP. */
  { int i; DWORD perr = 0;
    if (!pipe_dead) {
    for (i = 0; i < 10; i++) {
      HANDLE p = CreateFileA("\\\\.\\pipe\\gmproxy", GENERIC_READ | GENERIC_WRITE,
        0, NULL, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, NULL);
      if (p != INVALID_HANDLE_VALUE) {
        use_pipe = 1;
        nc_cached = s = (SOCKET)p;
        return s;
      }
      perr = GetLastError();
      if (perr != ERROR_PIPE_BUSY) break;
      WaitNamedPipeA("\\\\.\\pipe\\gmproxy", 2000);
    }
    if (perr != ERROR_PIPE_BUSY) pipe_dead = 1; /* absent, not busy: never again */
    gm_log("pipeerr=%lu\n", (unsigned long)perr);
    }
  }
#endif
  /* Blind reuse: no WSA validation calls here. At storm time even
     ioctlsocket/recv fail, so validating would discard good sockets.
     A dead socket just fails net_call and gets closed there. */
  if (nc_cached != INVALID_SOCKET) return nc_cached;
  if (nc_pool_n > 0) { s = nc_pool[--nc_pool_n]; nc_cached = s; return s; }
  s = dial(host_ip);
  if (s == INVALID_SOCKET) return INVALID_SOCKET;
#ifndef _WIN32
  if (!host_ip || strncmp(host_ip, "vsock:", 6) != 0) {
    gm_resp_get_ep_t ep;
    memset(&ep, 0, sizeof ep);
      if (net_call_into(s, GM_OP_GET_EP, 0, NULL, &ep, sizeof ep,
                      NULL, 0, NULL, NULL) == 0 &&
        ep.ipv4_be != 0 && ep.port != 0) {
      int ds = socket(AF_INET, SOCK_STREAM, 0);
      if (ds >= 0) {
        struct sockaddr_in sa;
        int one = 1;
        int bsz = 4 * 1024 * 1024;
        memset(&sa, 0, sizeof sa);
        sa.sin_family = AF_INET;
        sa.sin_port = htons(ep.port);
        sa.sin_addr.s_addr = ep.ipv4_be;
        setsockopt(ds, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        setsockopt(ds, SOL_SOCKET, SO_SNDBUF, &bsz, sizeof bsz);
        setsockopt(ds, SOL_SOCKET, SO_RCVBUF, &bsz, sizeof bsz);
        if (connect(ds, (struct sockaddr *)&sa, sizeof sa) == 0) {
          closesocket(s);
          s = (SOCKET)ds;
        } else {
          close(ds);
        }
        memset(&sa, 0, sizeof sa);
      }
    }
    memset(&ep, 0, sizeof ep);
  }
#endif
  nc_cached = s;
  /* One-time prefill while WSA is healthy: storm-time socket() always
     fails (10093), so these spares are the only way to reach host.
     Runs once, never per-call (per-call top-up stalled single-threaded
     server). Best-effort, silent. */
  { static int prefilled = 0;
    int want;
    if (!prefilled && !use_pipe) {
      prefilled = 1;
      for (want = 0; want < 3; want++) {
        SOCKET q = dial(host_ip);
        if (q == INVALID_SOCKET) break;
        if (nc_pool_n < NC_POOL_CAP) nc_pool[nc_pool_n++] = q;
        else { closesocket(q); break; }
      }
    }
  }
  return s;
}

#ifdef _WIN32
static int pipe_read_to(HANDLE p, void *b, uint32_t n, DWORD ms) {
  char *q = (char *)b;
  while (n > 0) {
    OVERLAPPED ov; DWORD r = 0; BOOL ok;
    memset(&ov, 0, sizeof ov);
    ov.hEvent = CreateEvent(NULL, TRUE, FALSE, NULL);
    if (!ov.hEvent) return -1;
    ok = ReadFile(p, q, n, &r, &ov);
    if (!ok && GetLastError() == ERROR_IO_PENDING) {
      if (WaitForSingleObject(ov.hEvent, ms) == WAIT_OBJECT_0)
        ok = GetOverlappedResult(p, &ov, &r, FALSE);
      else { CancelIo(p); GetOverlappedResult(p, &ov, &r, TRUE); CloseHandle(ov.hEvent); return -1; }
    }
    CloseHandle(ov.hEvent);
    if (!ok || r == 0) return -1;
    q += r;
    n -= r;
  }
  return 0;
}
#endif // _WIN32 pipe transport

static int net_send_frame(SOCKET s, uint32_t op, uint32_t req_bytes, const void *req) {
  gm_header_t h;
  uint8_t coal[sizeof(gm_header_t) + 4096];
  DWORD t0 = GetTickCount();

  net_call_stage = 0; net_call_ms = 0; net_call_wsa = 0;
  h.magic = GPUMIXER_MAGIC;
  h.op = op;
  h.len = req_bytes;
#ifdef _WIN32
  if (use_pipe) {
    HANDLE p = (HANDLE)s;
    DWORD n = 0;
    if (s == INVALID_SOCKET) { net_call_stage = 20; return NET_ERR; }
    if (req_bytes > 0 && !req) { net_call_stage = 20; return NET_ERR; }
    if (req_bytes > 0 && req_bytes <= 4096) {
      DWORD tot = (DWORD)(sizeof h + req_bytes);
      memcpy(coal, &h, sizeof h);
      memcpy(coal + sizeof h, req, req_bytes);
      if (!WriteFile(p, coal, tot, &n, NULL) || n != tot) { net_call_stage = 21; net_call_ms = GetTickCount() - t0; return NET_ERR; }
      return 0;
    }
    if (!WriteFile(p, &h, sizeof h, &n, NULL) || n != sizeof h) { net_call_stage = 21; net_call_ms = GetTickCount() - t0; return NET_ERR; }
    if (req_bytes > 0 && (!WriteFile(p, req, req_bytes, &n, NULL) || n != req_bytes)) { net_call_stage = 22; net_call_ms = GetTickCount() - t0; return NET_ERR; }
    return 0;
  }
#endif
  if (s == INVALID_SOCKET) { net_call_stage = 10; return NET_ERR; }
  if (req_bytes > 0 && !req) { net_call_stage = 10; return NET_ERR; }
#ifdef _WIN32
  /* WSA top-up: torch/cudart unbalanced WSACleanup zeroes the tiny
   * startup refcount mid-run (10093). Per-call +8 keeps us ahead. */
  { WSADATA wt; int wtk; for (wtk = 0; wtk < 8; wtk++) WSAStartup(MAKEWORD(2, 2), &wt); }
#endif
  if (req_bytes > 0 && req_bytes <= 4096) {
    /* Coalesce header and small request to avoid two TCP_NODELAY segments. */
    uint32_t tot = (uint32_t)sizeof h + req_bytes;
    memcpy(coal, &h, sizeof h);
    memcpy(coal + sizeof h, req, req_bytes);
    if (send_all(s, coal, tot)) { net_call_stage = 11; net_call_wsa = WSAGetLastError(); net_call_ms = GetTickCount() - t0; return NET_ERR; }
    return 0;
  }
  if (send_all(s, &h, sizeof h)) { net_call_stage = 11; net_call_wsa = WSAGetLastError(); net_call_ms = GetTickCount() - t0; return NET_ERR; }
  if (req_bytes > 0 && send_all(s, req, req_bytes)) { net_call_stage = 12; net_call_wsa = WSAGetLastError(); net_call_ms = GetTickCount() - t0; return NET_ERR; }
  return 0;
}

#define NET_BATCH_DEF 65536u
#define NET_BATCH_MAX (1024u * 1024u)
static uint8_t net_batch_buf[NET_BATCH_MAX];
static uint32_t net_batch_len = 0;
static SOCKET net_batch_sock = INVALID_SOCKET;
static uint32_t net_batch_cap(void) {
  static int init = 0;
  static uint32_t cap = NET_BATCH_DEF;
  if (!init) {
    const char *e = getenv("GM_BATCH_KB");
    if (e && *e) {
      unsigned long kb = strtoul(e, NULL, 10);
      if (kb == 0) cap = 0;
      else if (kb <= 1024ul) cap = (uint32_t)kb * 1024u;
      else cap = NET_BATCH_MAX;
    }
    init = 1;
  }
  return cap;
}
#ifdef _WIN32
static CRITICAL_SECTION net_batch_cs;
static INIT_ONCE net_batch_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK net_batch_init_cb(PINIT_ONCE o, PVOID p, PVOID *c) {
  (void)o; (void)p; (void)c;
  InitializeCriticalSection(&net_batch_cs);
  return TRUE;
}
static void net_batch_lock(void) {
  InitOnceExecuteOnce(&net_batch_once, net_batch_init_cb, NULL, NULL);
  EnterCriticalSection(&net_batch_cs);
}
static void net_batch_unlock(void) { LeaveCriticalSection(&net_batch_cs); }
#else
#include <pthread.h>
static pthread_mutex_t net_batch_mtx = PTHREAD_MUTEX_INITIALIZER;
static void net_batch_lock(void) { pthread_mutex_lock(&net_batch_mtx); }
static void net_batch_unlock(void) { pthread_mutex_unlock(&net_batch_mtx); }
#endif

static int net_batch_flush_locked(SOCKET s) {
  if (net_batch_len == 0) return 0;
  SOCKET target = (net_batch_sock != INVALID_SOCKET) ? net_batch_sock : s;
  uint32_t n = net_batch_len;
  net_batch_len = 0;
  net_batch_sock = INVALID_SOCKET;
  if (target == INVALID_SOCKET) return 0;
  if (send_all(target, net_batch_buf, n)) {
    net_call_stage = 11;
    net_call_wsa = WSAGetLastError();
    return NET_ERR;
  }
  return 0;
}

int net_flush(SOCKET s) {
  int rc;
  net_batch_lock();
  rc = net_batch_flush_locked(s);
  net_batch_unlock();
  return rc;
}

int net_send_async(SOCKET s, uint32_t op, uint32_t req_bytes, const void *req) {
  uint32_t full_op = (op & GM_OP_MASK) | GM_FLAG_NO_REPLY;
#ifdef _WIN32
  if (use_pipe) return net_send_frame(s, full_op, req_bytes, req);
#endif
  if (s == INVALID_SOCKET) { net_call_stage = 10; return NET_ERR; }
  if (req_bytes > 0 && !req) { net_call_stage = 10; return NET_ERR; }
  net_batch_lock();
  if (net_batch_sock != INVALID_SOCKET && net_batch_sock != s) {
    if (net_batch_flush_locked(net_batch_sock) == NET_ERR) {
      net_batch_unlock();
      return NET_ERR;
    }
  }
  uint32_t cap = net_batch_cap();
  uint32_t tot = (uint32_t)sizeof(gm_header_t) + req_bytes;
  if (cap >= sizeof(gm_header_t) && req_bytes <= cap - sizeof(gm_header_t)) {
    if (net_batch_len + tot > cap) {
      if (net_batch_flush_locked(s) == NET_ERR) {
        net_batch_unlock();
        return NET_ERR;
      }
    }
    gm_header_t h;
    h.magic = GPUMIXER_MAGIC;
    h.op = full_op;
    h.len = req_bytes;
    memcpy(net_batch_buf + net_batch_len, &h, sizeof h);
    if (req_bytes > 0) memcpy(net_batch_buf + net_batch_len + sizeof h, req, req_bytes);
    net_batch_len += tot;
    net_batch_sock = s;
    net_batch_unlock();
    return 0;
  }
  if (net_batch_flush_locked(s) == NET_ERR) {
    net_batch_unlock();
    return NET_ERR;
  }
  net_batch_unlock();
  return net_send_frame(s, full_op, req_bytes, req);
}

static int net_send_sync(SOCKET s, uint32_t op, uint32_t req_bytes, const void *req) {
  net_batch_lock();
  if (net_batch_len > 0) {
    uint32_t cap = net_batch_cap();
    if (net_batch_sock == s &&
        cap >= sizeof(gm_header_t) &&
        req_bytes <= cap - sizeof(gm_header_t) &&
        net_batch_len + sizeof(gm_header_t) + req_bytes <= cap) {
      gm_header_t h;
      int rc;
      h.magic = GPUMIXER_MAGIC;
      h.op = op;
      h.len = req_bytes;
      memcpy(net_batch_buf + net_batch_len, &h, sizeof h);
      if (req_bytes > 0) memcpy(net_batch_buf + net_batch_len + sizeof h, req, req_bytes);
      net_batch_len += (uint32_t)sizeof(gm_header_t) + req_bytes;
      rc = net_batch_flush_locked(s);
      net_batch_unlock();
      return rc;
    }
    if (net_batch_flush_locked(s) == NET_ERR) {
      net_batch_unlock();
      return NET_ERR;
    }
  }
  net_batch_unlock();
  return net_send_frame(s, op, req_bytes, req);
}

int net_call(SOCKET s, uint32_t op, uint32_t req_bytes, const void *req,
             void **resp_out, uint32_t *resp_len_out) {
  gm_header_t rh;
  int32_t st;
  uint32_t n;
  char *buf;
  DWORD t0 = GetTickCount();

  if (resp_out) *resp_out = NULL;
  if (resp_len_out) *resp_len_out = 0;
  if (net_send_sync(s, op, req_bytes, req) == NET_ERR) return NET_ERR;
#ifdef _WIN32
  if (use_pipe) {
    /* Pipe transport: same framing, WriteFile exact, reads time out
       (30s) so a stuck proxy/host surfaces as cs=23/25/27 not a hang. */
    HANDLE p = (HANDLE)s;
    if (pipe_read_to(p, &rh, sizeof rh, 120000)) { net_call_stage = 23; net_call_ms = GetTickCount() - t0; return NET_ERR; }
    if (rh.magic != GPUMIXER_MAGIC || rh.len < sizeof st || rh.len > GM_MAX_XFER_BYTES) { net_call_stage = 24; net_call_ms = GetTickCount() - t0; return NET_ERR; }
    if (pipe_read_to(p, &st, sizeof st, 120000)) { net_call_stage = 25; net_call_ms = GetTickCount() - t0; return NET_ERR; }
    n = rh.len - (uint32_t)sizeof st;
    if (n == 0) return (int)st;
    buf = malloc(n);
    if (!buf) { net_call_stage = 26; return NET_ERR; }
    if (pipe_read_to(p, buf, n, 120000)) { free(buf); net_call_stage = 27; net_call_ms = GetTickCount() - t0; return NET_ERR; }
    if (resp_out) *resp_out = buf; else free(buf);
    if (resp_len_out) *resp_len_out = n;
    return (int)st;
  }
#endif

  if (recv_all(s, &rh, sizeof rh)) { net_call_stage = 13; net_call_wsa = WSAGetLastError(); net_call_ms = GetTickCount() - t0; return NET_ERR; }
  if (rh.magic != GPUMIXER_MAGIC || rh.len < sizeof st || rh.len > GM_MAX_XFER_BYTES) { net_call_stage = 14; net_call_ms = GetTickCount() - t0; return NET_ERR; }
  if (recv_all(s, &st, sizeof st)) { net_call_stage = 15; net_call_ms = GetTickCount() - t0; return NET_ERR; }

  n = rh.len - (uint32_t)sizeof st;
  if (n == 0) return (int)st;
  buf = malloc(n);
  if (!buf) { net_call_stage = 16; return NET_ERR; } // connection now out of sync; caller must close
  if (recv_all(s, buf, n)) {
    free(buf);
    net_call_stage = 17; net_call_ms = GetTickCount() - t0;
    return NET_ERR;
  }
  // Bytes always consumed so the stream stays in sync, even if caller ignores them.
  if (resp_out)
    *resp_out = buf;
  else
    free(buf);
  if (resp_len_out) *resp_len_out = n;
  return (int)st;
}

#ifndef _WIN32
#include <sys/uio.h>
#endif

int net_call_iov(SOCKET s, uint32_t op,
                 const void *hdr_req, uint32_t hdr_req_len,
                 const void *payload, uint32_t payload_len) {
#ifdef _WIN32
  uint32_t tot = hdr_req_len + payload_len;
  uint8_t *both = (uint8_t *)malloc(tot);
  if (!both) { net_call_stage = 16; return NET_ERR; }
  if (hdr_req_len) memcpy(both, hdr_req, hdr_req_len);
  if (payload_len) memcpy(both + hdr_req_len, payload, payload_len);
  int rc = net_call(s, op, tot, both, NULL, NULL);
  free(both);
  return rc;
#else
  if (s == INVALID_SOCKET) { net_call_stage = 10; return NET_ERR; }
  if (net_flush(s) == NET_ERR) return NET_ERR;
  gm_header_t h;
  h.magic = GPUMIXER_MAGIC;
  h.op = op;
  h.len = hdr_req_len + payload_len;
  struct iovec iov[3];
  int iovcnt = 0;
  iov[iovcnt].iov_base = &h;
  iov[iovcnt].iov_len = sizeof h;
  iovcnt++;
  if (hdr_req_len > 0) {
    iov[iovcnt].iov_base = (void *)hdr_req;
    iov[iovcnt].iov_len = hdr_req_len;
    iovcnt++;
  }
  if (payload_len > 0) {
    iov[iovcnt].iov_base = (void *)payload;
    iov[iovcnt].iov_len = payload_len;
    iovcnt++;
  }
  int idx = 0;
  while (idx < iovcnt) {
    ssize_t w = writev(s, &iov[idx], iovcnt - idx);
    if (w < 0) {
      if (errno == EINTR) continue;
      net_call_stage = 11;
      net_call_wsa = errno;
      return NET_ERR;
    }
    size_t rem = (size_t)w;
    while (idx < iovcnt && rem >= iov[idx].iov_len) {
      rem -= iov[idx].iov_len;
      idx++;
    }
    if (idx < iovcnt && rem > 0) {
      iov[idx].iov_base = (uint8_t *)iov[idx].iov_base + rem;
      iov[idx].iov_len -= rem;
    }
  }
  gm_header_t rh;
  int32_t st;
  DWORD t0 = GetTickCount();
  if (recv_all(s, &rh, sizeof rh)) { net_call_stage = 13; net_call_wsa = WSAGetLastError(); net_call_ms = GetTickCount() - t0; return NET_ERR; }
  if (rh.magic != GPUMIXER_MAGIC || rh.len < sizeof st || rh.len > GM_MAX_XFER_BYTES) { net_call_stage = 14; net_call_ms = GetTickCount() - t0; return NET_ERR; }
  if (recv_all(s, &st, sizeof st)) { net_call_stage = 15; net_call_ms = GetTickCount() - t0; return NET_ERR; }
  uint32_t n = rh.len - (uint32_t)sizeof st;
  if (n > 0) {
    char *buf = malloc(n);
    if (!buf) { net_call_stage = 16; return NET_ERR; }
    if (recv_all(s, buf, n)) { free(buf); net_call_stage = 17; net_call_ms = GetTickCount() - t0; return NET_ERR; }
    free(buf);
  }
  return (int)st;
#endif
}

int net_call_into(SOCKET s, uint32_t op, uint32_t req_bytes, const void *req,
                  void *hdr_out, uint32_t hdr_bytes,
                  void *pay_out, uint32_t pay_cap,
                  void **alloc_out, uint32_t *pay_len_out) {
  gm_header_t rh;
  int32_t st;
  uint32_t n, got_hdr = 0, rem;
  DWORD t0 = GetTickCount();

  if (alloc_out) *alloc_out = NULL;
  if (pay_len_out) *pay_len_out = 0;
#ifdef _WIN32
  if (use_pipe) {
    void *resp = NULL;
    uint32_t rlen = 0;
    int rc = net_call(s, op, req_bytes, req, &resp, &rlen);
    if (rc == NET_ERR) return NET_ERR;
    if (resp && hdr_out && hdr_bytes > 0) {
      got_hdr = rlen < hdr_bytes ? rlen : hdr_bytes;
      memcpy(hdr_out, resp, got_hdr);
    }
    rem = rlen > got_hdr ? rlen - got_hdr : 0;
    if (rem > 0) {
      if (pay_out && rem <= pay_cap) {
        memcpy(pay_out, (uint8_t *)resp + got_hdr, rem);
      } else if (alloc_out) {
        *alloc_out = malloc(rem);
        if (!*alloc_out) { free(resp); net_call_stage = 26; return NET_ERR; }
        memcpy(*alloc_out, (uint8_t *)resp + got_hdr, rem);
      }
      if (pay_len_out) *pay_len_out = rem;
    }
    free(resp);
    return rc;
  }
#endif
  if (net_send_sync(s, op, req_bytes, req) == NET_ERR) return NET_ERR;
  if (recv_all(s, &rh, sizeof rh)) { net_call_stage = 13; net_call_wsa = WSAGetLastError(); net_call_ms = GetTickCount() - t0; return NET_ERR; }
  if (rh.magic != GPUMIXER_MAGIC || rh.len < sizeof st || rh.len > GM_MAX_XFER_BYTES) { net_call_stage = 14; net_call_ms = GetTickCount() - t0; return NET_ERR; }
  if (recv_all(s, &st, sizeof st)) { net_call_stage = 15; net_call_ms = GetTickCount() - t0; return NET_ERR; }

  n = rh.len - (uint32_t)sizeof st;
  if (n == 0) return (int)st;
  if (hdr_out && hdr_bytes > 0) {
    got_hdr = n < hdr_bytes ? n : hdr_bytes;
    if (recv_all(s, hdr_out, got_hdr)) { net_call_stage = 17; net_call_ms = GetTickCount() - t0; return NET_ERR; }
  }
  rem = n - got_hdr;
  if (rem == 0) return (int)st;
  if (pay_out && rem <= pay_cap) {
    if (recv_all(s, pay_out, rem)) { net_call_stage = 17; net_call_ms = GetTickCount() - t0; return NET_ERR; }
  } else {
    char *buf = malloc(rem);
    if (!buf) { net_call_stage = 16; return NET_ERR; }
    if (recv_all(s, buf, rem)) { free(buf); net_call_stage = 17; net_call_ms = GetTickCount() - t0; return NET_ERR; }
    if (alloc_out) *alloc_out = buf; else free(buf);
  }
  if (pay_len_out) *pay_len_out = rem;
  return (int)st;
}

void net_close(SOCKET s) {
  if (s == INVALID_SOCKET) return;
  net_batch_lock();
  if (net_batch_sock == s) {
    net_batch_len = 0;
    net_batch_sock = INVALID_SOCKET;
  }
  net_batch_unlock();
#ifdef _WIN32
  if (use_pipe) CloseHandle((HANDLE)s); else closesocket(s);
#else
  closesocket(s);
#endif
  if (s == nc_cached) nc_cached = INVALID_SOCKET;
}
