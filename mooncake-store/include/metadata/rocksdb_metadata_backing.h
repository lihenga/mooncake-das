#pragma once

// RocksdbMetadataBackingStore: the concrete rocksdb-backed MetadataBackingStore
// for the PoC. One rocksdb DB per master process, shared by all ObjectRoutes
// (one per tenant). Keys are `prefix || tenant || '\0' || user_key` in a single
// column family, mirroring the 3fs chunk_engine MetaKey scheme.
//
// rocksdb is an implementation detail kept entirely in the .cpp (PIMPL) so this
// header does not drag rocksdb headers into every TU that includes
// backing_store.h.
//
// See docs/source/design/store/metadata-cache-poc-design.md.

#include <memory>

#include "metadata/backing_store.h"
#include "metadata/metadata_cache_config.h"

namespace mooncake::route {

class RocksdbMetadataBackingStore final : public MetadataBackingStore {
   public:
    // Opens (or creates) the rocksdb at `config.rocksdb_path`. Returns nullptr
    // and logs on failure.
    static std::unique_ptr<RocksdbMetadataBackingStore> Open(
        const MetadataCacheConfig& config);

    ~RocksdbMetadataBackingStore() override;

    std::optional<std::string> Get(std::string_view tenant,
                                   std::string_view key) const override;
    void Put(std::string_view tenant, std::string_view key,
             std::string_view payload) override;
    void Erase(std::string_view tenant, std::string_view key) override;
    size_t ScanTenant(std::string_view tenant, const ScanFn& fn) const override;
    size_t Count(std::string_view tenant) const override;

   private:
    // PIMPL: the rocksdb::DB and WriteOptions live in the .cpp. Opaque handle
    // avoids exposing rocksdb headers (and its custom namespace) here.
    struct Impl;
    std::unique_ptr<Impl> impl_;
    RocksdbMetadataBackingStore(std::unique_ptr<Impl> impl);
};

}  // namespace mooncake::route
