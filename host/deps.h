#ifndef GM_DEPS_H
#define GM_DEPS_H

#include <stddef.h>
#ifdef _WIN32
#include <windows.h>
#else
#include "host_posix.h"
#endif

HMODULE deps_load_newest(const char *prefix);
int deps_find_newest(const char *prefix, char *out_path, size_t out_cap);
int deps_has_newest(const char *prefix);
void deps_warn_missing(const char *what);

#endif
