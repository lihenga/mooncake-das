// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0

#include "read_layout.h"

#include <algorithm>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "pyclient.h"

namespace mooncake {
namespace {
size_t CheckedAdd(size_t a, size_t b) {
    if (b > std::numeric_limits<size_t>::max() - a)
        throw std::overflow_error("read layout address/size overflow");
    return a + b;
}

size_t CheckedAddress(const ReadLayoutComponent& c, size_t row) {
    if (c.destination_stride &&
        row > std::numeric_limits<size_t>::max() / c.destination_stride)
        throw std::overflow_error("read layout row/stride overflow");
    const size_t address =
        CheckedAdd(c.destination_base, row * c.destination_stride);
    CheckedAdd(address, c.byte_count);
    if (address == 0)
        throw std::invalid_argument("read layout has a null destination");
    return address;
}
}  // namespace

ReadLayoutComponent::ReadLayoutComponent(size_t base, size_t stride,
                                         size_t bytes, size_t offset)
    : destination_base(base),
      destination_stride(stride),
      byte_count(bytes),
      source_offset(offset) {
    CheckedAdd(base, bytes);
    CheckedAdd(offset, bytes);
}

ReadLayoutDescriptor::ReadLayoutDescriptor(
    std::vector<std::string> input_keys, std::vector<size_t> input_rows,
    ReadKeyMapping mapping, std::vector<ReadLayoutComponent> input_components)
    : keys(std::move(input_keys)),
      rows(std::move(input_rows)),
      key_mapping(mapping),
      components(std::move(input_components)) {
    if (mapping != ReadKeyMapping::PER_ROW &&
        mapping != ReadKeyMapping::PER_ROW_COMPONENT)
        throw std::invalid_argument("invalid read key mapping");
    if (components.empty()) return;
    const size_t width =
        mapping == ReadKeyMapping::PER_ROW ? 1 : components.size();
    if (rows.size() > std::numeric_limits<size_t>::max() / width)
        throw std::overflow_error("read layout key count overflow");
    if (keys.size() != rows.size() * width)
        throw std::invalid_argument("read layout key/row/component mismatch");

    size_t row_bytes = 0;
    const auto bounds = std::minmax_element(rows.begin(), rows.end());
    for (const auto& component : components) {
        // The existing PyClient range API returns an int for each key.
        const size_t bytes = mapping == ReadKeyMapping::PER_ROW
                                 ? CheckedAdd(row_bytes, component.byte_count)
                                 : component.byte_count;
        if (bytes > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::overflow_error(
                "read layout per-key size exceeds INT_MAX");
        if (mapping == ReadKeyMapping::PER_ROW) row_bytes = bytes;
        if (!rows.empty()) {
            CheckedAddress(component, *bounds.first);
            CheckedAddress(component, *bounds.second);
        }
    }
}

std::vector<std::vector<int>> ReadIntoLayouts(
    PyClient& client,
    const std::vector<std::shared_ptr<ReadLayoutDescriptor>>& layouts) {
    size_t count = 0;
    for (const auto& layout : layouts) {
        if (!layout) throw std::invalid_argument("null read layout");
        if (!layout->components.empty())
            count = CheckedAdd(count, layout->keys.size());
    }
    std::vector<std::vector<int>> layout_results(layouts.size());
    if (!count) return layout_results;

    std::vector<std::string> keys;
    std::vector<std::vector<void*>> addresses;
    std::vector<std::vector<size_t>> sizes, offsets;
    keys.reserve(count);
    addresses.reserve(count);
    sizes.reserve(count);
    offsets.reserve(count);
    for (const auto& layout : layouts) {
        if (layout->components.empty()) continue;
        keys.insert(keys.end(), layout->keys.begin(), layout->keys.end());
        const bool per_row = layout->key_mapping == ReadKeyMapping::PER_ROW;
        for (size_t row : layout->rows) {
            if (per_row) {
                addresses.emplace_back();
                sizes.emplace_back();
                offsets.emplace_back();
                addresses.back().reserve(layout->components.size());
                sizes.back().reserve(layout->components.size());
                offsets.back().reserve(layout->components.size());
            }
            for (const auto& component : layout->components) {
                // Bounds were checked for the immutable row extrema at
                // creation.
                auto* address =
                    reinterpret_cast<void*>(component.destination_base +
                                            row * component.destination_stride);
                if (per_row) {
                    addresses.back().push_back(address);
                    sizes.back().push_back(component.byte_count);
                    offsets.back().push_back(component.source_offset);
                } else {
                    addresses.push_back({address});
                    sizes.push_back({component.byte_count});
                    offsets.push_back({component.source_offset});
                }
            }
        }
    }
    // Preserve duplicate keys and explicit zero-byte entries. The backend must
    // still check sessions, leases, and source bounds for these entries.
    const auto results = client.batch_get_into_multi_buffer_ranges(
        keys, addresses, sizes, offsets);
    if (results.size() != count)
        throw std::runtime_error(
            "read layout result count mismatch: expected=" +
            std::to_string(count) +
            " actual=" + std::to_string(results.size()));
    size_t position = 0;
    for (size_t i = 0; i < layouts.size(); ++i) {
        const auto& layout = *layouts[i];
        if (layout.components.empty()) continue;
        const size_t end = position + layout.keys.size();
        layout_results[i].assign(results.begin() + position,
                                 results.begin() + end);
        position = end;
    }
    return layout_results;
}

struct PreparedReadLayouts::Impl {
    struct Ranges {
        std::vector<std::string> keys;
        std::vector<std::vector<void*>> addresses;
        std::vector<std::vector<size_t>> sizes, offsets;
    };
    std::shared_ptr<PyClient> client;
    std::vector<std::shared_ptr<ReadLayoutDescriptor>> layouts;
    std::vector<std::pair<size_t, size_t>> row_bounds;
    std::map<std::vector<size_t>, Ranges> shapes;
    mutable std::mutex mutex;
    size_t builds = 0, reuses = 0;

    Impl(std::shared_ptr<PyClient> c,
         std::vector<std::shared_ptr<ReadLayoutDescriptor>> l)
        : client(std::move(c)), layouts(std::move(l)) {
        if (!client) throw std::invalid_argument("null read client");
        for (const auto& layout : layouts) {
            if (!layout) throw std::invalid_argument("null read layout");
            const auto bounds =
                std::minmax_element(layout->rows.begin(), layout->rows.end());
            row_bounds.emplace_back(layout->rows.empty() ? 0 : *bounds.first,
                                    layout->rows.empty() ? 0 : *bounds.second);
        }
    }

    std::vector<int> read(
        const std::vector<std::vector<ReadLayoutComponent>>& components) {
        std::unique_lock lock(mutex, std::try_to_lock);
        if (!lock.owns_lock())
            throw std::runtime_error("concurrent prepared layout read");
        if (components.size() != layouts.size())
            throw std::invalid_argument("read layout component count mismatch");
        std::vector<size_t> signature;
        size_t count = 0;
        for (size_t i = 0; i < layouts.size(); ++i) {
            const auto& layout = *layouts[i];
            const auto& items = components[i];
            signature.push_back(items.size());
            if (items.empty()) continue;
            const bool packed = layout.key_mapping == ReadKeyMapping::PER_ROW;
            const size_t width = packed ? 1 : items.size();
            if (layout.rows.size() > SIZE_MAX / width ||
                layout.keys.size() != layout.rows.size() * width)
                throw std::invalid_argument(
                    "read layout key/row/component mismatch");
            size_t bytes = 0;
            for (const auto& item : items) {
                bytes = packed ? CheckedAdd(bytes, item.byte_count)
                               : item.byte_count;
                if (bytes > size_t(std::numeric_limits<int>::max()))
                    throw std::overflow_error(
                        "read layout per-key size exceeds INT_MAX");
                if (!layout.rows.empty()) {
                    CheckedAddress(item, row_bounds[i].first);
                    CheckedAddress(item, row_bounds[i].second);
                }
            }
            count = CheckedAdd(count, layout.keys.size());
        }
        if (!count) return {};
        auto found = shapes.find(signature);
        const bool build = found == shapes.end();
        if (build) {
            // Bound metadata even if a caller supplies a different shape for
            // every layer. Typical hybrid pools alternate between two shapes.
            if (shapes.size() == 4) shapes.erase(shapes.begin());
            // Build off-map: allocation failure must not cache partial ranges.
            Ranges fresh;
            fresh.keys.reserve(count);
            fresh.addresses.reserve(count);
            fresh.sizes.reserve(count);
            fresh.offsets.reserve(count);
            for (size_t i = 0; i < layouts.size(); ++i) {
                const auto& layout = *layouts[i];
                const auto& items = components[i];
                if (items.empty()) continue;
                fresh.keys.insert(fresh.keys.end(), layout.keys.begin(),
                                  layout.keys.end());
                const size_t width =
                    layout.key_mapping == ReadKeyMapping::PER_ROW ? items.size()
                                                                  : 1;
                for (size_t k = 0; k < layout.keys.size(); ++k) {
                    fresh.addresses.emplace_back(width);
                    fresh.sizes.emplace_back(width);
                    fresh.offsets.emplace_back(width);
                }
            }
            found = shapes.emplace(signature, std::move(fresh)).first;
            ++builds;
        } else {
            ++reuses;
        }
        auto& ranges = found->second;
        size_t key = 0;
        for (size_t i = 0; i < layouts.size(); ++i) {
            const auto& layout = *layouts[i];
            const auto& items = components[i];
            if (items.empty()) continue;
            const bool packed = layout.key_mapping == ReadKeyMapping::PER_ROW;
            for (size_t row : layout.rows) {
                size_t component = 0;
                for (const auto& item : items) {
                    ranges.addresses[key][component] = reinterpret_cast<void*>(
                        item.destination_base + row * item.destination_stride);
                    ranges.sizes[key][component] = item.byte_count;
                    ranges.offsets[key][component] = item.source_offset;
                    if (packed)
                        ++component;
                    else
                        ++key;
                }
                if (packed) ++key;
            }
        }
        const auto results = client->batch_get_into_multi_buffer_ranges(
            ranges.keys, ranges.addresses, ranges.sizes, ranges.offsets);
        if (results.size() != count)
            throw std::runtime_error("read layout result count mismatch");
        std::vector<int> failures;
        for (size_t k = 0; k < results.size(); ++k) {
            size_t expected = 0;
            for (size_t bytes : ranges.sizes[k]) expected += bytes;
            if (results[k] < 0 || size_t(results[k]) != expected)
                failures.push_back(results[k]);
        }
        return failures;
    }
};

PreparedReadLayouts::PreparedReadLayouts(
    std::shared_ptr<PyClient> client,
    std::vector<std::shared_ptr<ReadLayoutDescriptor>> layouts)
    : impl_(std::make_unique<Impl>(std::move(client), std::move(layouts))) {}
PreparedReadLayouts::~PreparedReadLayouts() = default;
std::vector<int> PreparedReadLayouts::read(
    const std::vector<std::vector<ReadLayoutComponent>>& components) {
    return impl_->read(components);
}
std::vector<size_t> PreparedReadLayouts::stats() const {
    std::lock_guard lock(impl_->mutex);
    return {impl_->builds, impl_->reuses, impl_->shapes.size()};
}
}  // namespace mooncake
