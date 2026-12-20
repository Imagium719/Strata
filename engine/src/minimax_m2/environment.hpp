#pragma once
#include <cstdlib>

namespace mm2 {
// Preserve external kernel overrides. Windows deletes a variable with an empty value.
inline int set_env(const char* name, const char* value, bool replace = true) {
#ifdef _WIN32
    if (!replace && std::getenv(name)) return 0;
    return _putenv_s(name, value ? value : "");
#else
    return value ? setenv(name, value, replace) : unsetenv(name);
#endif
}
} // namespace mm2
