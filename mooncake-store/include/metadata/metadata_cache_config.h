#pragma once

// MetadataCacheConfig: runtime configuration for the optional rocksdb-backed
// metadata cache on ObjectRoute (the PoC variant). When `enabled` is false the
// route is pure in-memory — the shipped behavior. When enabled, a
// MetadataBackingStore (rocksdb) holds the FULL metadata set and the route's
// in-memory stripes hold a BOUNDED subset, lifted on read miss and evicted
// back to rocksdb under LRU pressure.
//
// Memory occupancy is bounded by two independent budgets (bytes and entry
// count), each with high/low watermarks — the same convention the rest of
// mooncake uses (OffsetAllocatorBackendConfig). Crossing EITHER high watermark
// triggers eviction, which drives BOTH totals down to their LOW watermark.
//
// See docs/source/design/store/metadata-cache-poc-design.md.

#include <chrono>
#include <cstddef>
#include <string>

namespace mooncake {

enum class MetadataEvictionPolicy {
    kNone,  // no eviction; mem grows unbounded (testing only)
    kFifo,  // evict oldest by insertion order
    kLru,   // evict least-recently-used (default)
};

struct MetadataCacheConfig {
    // --- enable / location ---
    bool enabled = false;
    std::string rocksdb_path;        // empty => derive under persistent storage dir
    bool rocksdb_read_only = false;
    bool write_through = true;       // persist on every write release

    // --- MEMORY OCCUPANCY BUDGET ---
    // A single knob: the total resident memory budget. When set, the byte
    // watermarks default to high_ratio/low_ratio of it unless overridden.
    // 0 leaves the byte budget to the explicit watermarks below (or disabled).
    size_t memory_budget_bytes = 0;

    // Byte watermarks. 0 disables the byte budget. Crossing high triggers
    // eviction that drives live_bytes down to low.
    size_t high_watermark_bytes = 0;
    size_t low_watermark_bytes = 0;
    double high_ratio_bytes = 0.90;
    double low_ratio_bytes = 0.80;

    // Entry-count watermarks, symmetric with bytes. 0 disables the count budget.
    size_t high_watermark_keys = 0;
    size_t low_watermark_keys = 0;
    double high_ratio_keys = 0.95;
    double low_ratio_keys = 0.90;

    // --- eviction behavior ---
    MetadataEvictionPolicy eviction_policy = MetadataEvictionPolicy::kLru;
    // Cap on work done on a single insert-triggered sweep.
    size_t max_evict_per_sweep = 4096;
    // Maintenance-tick interval for retrying pinned-entry eviction.
    std::chrono::milliseconds maintenance_interval{1000};

    // --- startup ---
    // If true, bulk-load all rocksdb entries into mem on Open (amortizes
    // first-access lift). Default false: lazy lift on first access.
    bool warm_start = false;

    // Resolves high/low watermarks from ratios when explicit values are 0,
    // and validates (low < high, ratios in (0,1]). Returns false (and leaves
    // the config as-is) on invalid input instead of throwing.
    bool ResolveAndValidate();

    static MetadataCacheConfig FromEnvironment();
};

}  // namespace mooncake
