#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace mooncake {
// Called under the session mutex. Ordinary session end still detaches buffers
// immediately; this periodic sweep only rescues exceptional orphaned buffers.
class SessionPrefetchGcSchedule {
   public:
    bool Due(std::chrono::steady_clock::time_point now) {
        if (now < next_) return false;
        next_ = now + std::chrono::seconds(1);
        return true;
    }

   private:
    std::chrono::steady_clock::time_point next_{};
};

struct SessionRangeAccessRecord {
    std::string source;
    bool success{true};
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    size_t compact_at{64};

    void AddRange(uint64_t offset, uint64_t size) {
        ranges.emplace_back(offset, size);
        // Bound duplicate retention for callers that reread a long-lived
        // session. Exponential growth avoids sorting every fixed-size append.
        if (ranges.size() >= compact_at) Compact();
    }

    void Compact() {
        std::sort(ranges.begin(), ranges.end());
        ranges.erase(std::unique(ranges.begin(), ranges.end()), ranges.end());
        compact_at = ranges.size() * 2 + 64;
    }

    uint64_t UniqueBytes() {
        // Keep per-layer writes contiguous; deduplicate once at session end.
        Compact();
        uint64_t bytes = 0;
        for (const auto& range : ranges) bytes += range.second;
        return bytes;
    }
};
}  // namespace mooncake
