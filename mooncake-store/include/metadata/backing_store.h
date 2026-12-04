#pragma once

// MetadataBackingStore: an optional durable backing store that
// route::ObjectRoute uses to lift/persist/erase object metadata, transparently
// to every caller (MetadataAccessorRO/RW, cursors, GetAllKeys). When the
// backing is null the route is pure in-memory — the shipped behavior.
//
// This is the PoC variant of the metadata-cache design: ONE structure
// (ObjectRoute) backed by rocksdb, so the code that *uses* metadata does not
// change. See docs/source/design/store/metadata-cache-poc-design.md.
//
// The on-disk value is the struct_pack-serialized MetadataPayload already used
// by the OpLog path (master_service.cpp SerializeMetadataForOpLog*), so the
// backing's format is aligned with the existing serialization and no second
// serializer is introduced.

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "metadata_store.h"  // MetadataPayload

namespace mooncake::route {

class MetadataBackingStore {
   public:
    virtual ~MetadataBackingStore() = default;

    // Lift one key's serialized payload (a struct_pack::serialize(MetadataPayload)
    // result) from the backing store. nullopt when the key is absent.
    //
    // Called inside ObjectRoute::FindSlot on a stripe-map miss, BEFORE the
    // exclusive stripe lock is taken for the fill.
    virtual std::optional<std::string> Get(std::string_view tenant,
                                           std::string_view key) const = 0;

    // Persist (insert or overwrite) one key's payload. Called from
    // Namespace::OnWriteRelease after a publish or a metadata mutation.
    virtual void Put(std::string_view tenant, std::string_view key,
                     std::string_view payload) = 0;

    // Delete one key. Called from ObjectRoute::TearDownLocked on erase.
    virtual void Erase(std::string_view tenant, std::string_view key) = 0;

    // Iterate ALL keys for a tenant, for GetAllKeys full-coverage and for
    // startup warm-start. The callback receives (key, payload) and may stop
    // iteration by returning false. Returns the number of entries visited.
    using ScanFn =
        std::function<bool(std::string_view key, std::string_view payload)>;
    virtual size_t ScanTenant(std::string_view tenant,
                              const ScanFn& fn) const = 0;

    // Per-tenant entry count (the full-set count). Used by
    // ObjectRoute::ObjectCountTotal so quota/listing need not lift everything.
    virtual size_t Count(std::string_view tenant) const = 0;
};

// A no-op backing for tests and for the legacy default (pure in-memory route).
// Get returns nullopt, Put/Erase are no-ops, Scan/Count return 0.
class NullMetadataBackingStore final : public MetadataBackingStore {
   public:
    std::optional<std::string> Get(std::string_view,
                                   std::string_view) const override {
        return std::nullopt;
    }
    void Put(std::string_view, std::string_view,
             std::string_view) override {}
    void Erase(std::string_view, std::string_view) override {}
    size_t ScanTenant(std::string_view, const ScanFn&) const override {
        return 0;
    }
    size_t Count(std::string_view) const override { return 0; }
};

}  // namespace mooncake::route
