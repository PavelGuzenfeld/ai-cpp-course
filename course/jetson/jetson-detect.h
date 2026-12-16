#pragma once

#include <cstdio>
#include <cstring>

constexpr const char* DEVICE_TREE_MODEL_PATH = "/proc/device-tree/model";
constexpr const char* TEGRA_RELEASE_PATH     = "/etc/nv_tegra_release";

static bool read_file(const char* path, char* buf, size_t size)
{
    FILE* f = fopen(path, "r");
    if (!f) return false;
    size_t nread = fread(buf, 1, size - 1, f);
    fclose(f);
    buf[nread] = '\0';
    return nread > 0;
}

static bool model_names_jetson(const char* model_path)
{
    char buf[256];
    if (!read_file(model_path, buf, sizeof(buf))) return false;

    for (char* c = buf; *c; ++c) {
        if (*c >= 'A' && *c <= 'Z') *c += 32;
    }
    return strstr(buf, "jetson") != nullptr || strstr(buf, "nvidia") != nullptr;
}

static bool tegra_release_parses(const char* release_path)
{
    char buf[256];
    if (!read_file(release_path, buf, sizeof(buf))) return false;

    int major = 0;
    char revision[32] = {};
    return sscanf(buf, "# R%d (release), REVISION: %31s", &major, revision) == 2;
}

static bool is_jetson(const char* model_path = DEVICE_TREE_MODEL_PATH,
                      const char* release_path = TEGRA_RELEASE_PATH)
{
    return model_names_jetson(model_path) || tegra_release_parses(release_path);
}
