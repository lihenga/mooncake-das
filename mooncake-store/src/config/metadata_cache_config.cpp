#include "metadata/metadata_cache_config.h"

#include <glog/logging.h>

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace mooncake {

namespace {

// Environment variable names for the metadata cache. Kept local to this TU so
// the PoC does not require editing mooncake-common/include/environment_variables.h
// (it can be migrated to the MC_DEFINE_ENV_VAR registry later). Follows the
// MC_STORE_* naming convention used by LocalHotCacheEnvironmentVariables.
constexpr const char* kEnvEnabled = "MC_STORE_METADATA_CACHE_ENABLED";
constexpr const char* kEnvPath = "MC_STORE_METADATA_CACHE_PATH";
constexpr const char* kEnvMemoryBudget = "MC_STORE_METADATA_CACHE_MEMORY_BUDGET_BYTES";
constexpr const char* kEnvHighBytes = "MC_STORE_METADATA_CACHE_HIGH_WATERMARK_BYTES";
constexpr const char* kEnvLowBytes = "MC_STORE_METADATA_CACHE_LOW_WATERMARK_BYTES";
constexpr const char* kEnvHighKeys = "MC_STORE_METADATA_CACHE_HIGH_WATERMARK_KEYS";
constexpr const char* kEnvLowKeys = "MC_STORE_METADATA_CACHE_LOW_WATERMARK_KEYS";
constexpr const char* kEvictionPolicy = "MC_STORE_METADATA_CACHE_EVICTION_POLICY";
constexpr const char* kEnvMaxEvict = "MC_STORE_METADATA_CACHE_MAX_EVICT_PER_SWEEP";
constexpr const char* kEnvWarmStart = "MC_STORE_METADATA_CACHE_WARM_START";

// Direct getenv wrapper (the PoC reads its own env vars and does not need the
// typed EnvironmentVariable registry). Returns "" for unset.
std::string GetEnvStr(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr ? std::string(v) : std::string();
}

// Parse a non-negative size_t from an env var, returning fallback on
// missing/invalid. Mirrors the lenient parsing in local_hot_cache_config.cpp.
size_t ParseSizeEnv(const char* var, size_t fallback) {
    const std::string raw = GetEnvStr(var);
    if (raw.empty()) return fallback;
    try {
        const unsigned long long v = std::stoull(raw, nullptr, 10);
        return static_cast<size_t>(v);
    } catch (const std::exception&) {
        LOG(WARNING) << "Invalid " << var << "='" << raw << "', using default";
        return fallback;
    }
}

bool ParseBoolEnv(const char* var, bool fallback) {
    const std::string raw = GetEnvStr(var);
    if (raw.empty()) return fallback;
    return raw == "1" || raw == "true" || raw == "True" || raw == "TRUE";
}

}  // namespace

bool MetadataCacheConfig::ResolveAndValidate() {
    auto clamp_ratio = [](double r) {
        return (r > 0.0 && r <= 1.0) ? r : 0.0;
    };
    high_ratio_bytes = clamp_ratio(high_ratio_bytes);
    low_ratio_bytes = clamp_ratio(low_ratio_bytes);
    high_ratio_keys = clamp_ratio(high_ratio_keys);
    low_ratio_keys = clamp_ratio(low_ratio_keys);

    // Derive byte watermarks from the budget when explicit ones are absent.
    if (memory_budget_bytes > 0) {
        if (high_watermark_bytes == 0 && high_ratio_bytes > 0.0)
            high_watermark_bytes =
                static_cast<size_t>(memory_budget_bytes * high_ratio_bytes);
        if (low_watermark_bytes == 0 && low_ratio_bytes > 0.0)
            low_watermark_bytes =
                static_cast<size_t>(memory_budget_bytes * low_ratio_bytes);
    }

    // Validate: for any enabled budget, low < high.
    if (high_watermark_bytes != 0 && low_watermark_bytes != 0 &&
        low_watermark_bytes >= high_watermark_bytes) {
        LOG(ERROR) << "MetadataCacheConfig: low_watermark_bytes ("
                   << low_watermark_bytes << ") >= high_watermark_bytes ("
                   << high_watermark_bytes << ")";
        return false;
    }
    if (high_watermark_keys != 0 && low_watermark_keys != 0 &&
        low_watermark_keys >= high_watermark_keys) {
        LOG(ERROR) << "MetadataCacheConfig: low_watermark_keys ("
                   << low_watermark_keys << ") >= high_watermark_keys ("
                   << high_watermark_keys << ")";
        return false;
    }
    if (high_watermark_bytes == 0 && high_watermark_keys == 0 && enabled) {
        LOG(WARNING) << "MetadataCacheConfig: enabled but no memory budget set; "
                     << "cache will run with no eviction (kNone)";
        eviction_policy = MetadataEvictionPolicy::kNone;
    }
    return true;
}

MetadataCacheConfig MetadataCacheConfig::FromEnvironment() {
    MetadataCacheConfig config;
    config.enabled = ParseBoolEnv(kEnvEnabled, false);
    config.rocksdb_path = GetEnvStr(kEnvPath);
    config.rocksdb_read_only = false;
    config.memory_budget_bytes = ParseSizeEnv(kEnvMemoryBudget, 0);
    config.high_watermark_bytes = ParseSizeEnv(kEnvHighBytes, 0);
    config.low_watermark_bytes = ParseSizeEnv(kEnvLowBytes, 0);
    config.high_watermark_keys = ParseSizeEnv(kEnvHighKeys, 0);
    config.low_watermark_keys = ParseSizeEnv(kEnvLowKeys, 0);
    config.max_evict_per_sweep = ParseSizeEnv(kEnvMaxEvict, 4096);
    config.warm_start = ParseBoolEnv(kEnvWarmStart, false);

    const std::string policy = GetEnvStr(kEvictionPolicy);
    if (!policy.empty()) {
        if (policy == "none") {
            config.eviction_policy = MetadataEvictionPolicy::kNone;
        } else if (policy == "fifo") {
            config.eviction_policy = MetadataEvictionPolicy::kFifo;
        } else if (policy == "lru") {
            config.eviction_policy = MetadataEvictionPolicy::kLru;
        }
    }

    config.ResolveAndValidate();
    return config;
}

}  // namespace mooncake
