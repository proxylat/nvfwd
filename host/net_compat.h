/* Host-side Win32/POSIX compat for the CUDA driver loader and sockets.
 * Windows (mingw): uses <windows.h>, LoadLibraryA/GetProcAddress, nvcuda.dll.
 * POSIX: maps loader and socket names onto dlopen/close/errno. */

#ifndef GM_HOST_NET_COMPAT_H
#define GM_HOST_NET_COMPAT_H

#ifdef _WIN32
#ifdef _WIN32
#include <windows.h>
#else
#include "host_posix.h"
#endif
#define GM_NVCUDA_NAME "nvcuda.dll"
#else
#include <dlfcn.h>
#include <errno.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/socket.h>
#include <netdb.h>
#include <arpa/inet.h>
typedef void *HMODULE;
typedef void *FARPROC;
#ifndef LoadLibraryA
#define LoadLibraryA(p) dlopen((p), RTLD_NOW | RTLD_LOCAL)
#endif
#define GetProcAddress(h, n) dlsym((h), (n))
#ifndef GM_HOST_POSIX_H
#define FreeLibrary(h) dlclose(h)
#endif
#define GetModuleHandleA(n) dlopen((n), RTLD_LAZY | RTLD_NOLOAD)
#define GM_NVCUDA_NAME "libcuda.so.1"
#define GM_NVCUDA_PATH "libcuda.so.1"
typedef int SOCKET;
#define INVALID_SOCKET (-1)
#define SOCKET_ERROR (-1)
#define closesocket close
#define WSAGetLastError() (errno)
#endif

#endif
