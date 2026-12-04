#include "metadata/rocksdb_metadata_backing.h"

#include <glog/logging.h>

#include <rocksdb/db.h>
#include <rocksdb/filter_policy.h>
#include <rocksdb/merge_operator.h>
#include <rocksdb/options.h>
#include <rocksdb/slice.h>
#include <rocksdb/table.h>
#include <rocksdb/write_batch.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <system_error>
#include <utility>
#include <vector>

// 3fs builds rocksdb with ROCKSDB_NAMESPACE=rocksdb_internal, so the headers
// declare types in namespace ROCKSDB_NAMESPACE (== rocksdb_internal). Alias it
// back to `rocksdb` so this TU can write `rocksdb::DB` etc.
namespace rocksdb = ROCKSDB_NAMESPACE;

namespace mooncake::route {

namespace {

// Key prefix bytes, one per index family, in one column family. Mirrors the
// 3fs MetaKey scheme (meta/meta_key.rs): a single rocksdb holds all families,
// separated by prefix.
constexpr uint8_t kObjectMetaPrefix = 1;  // (tenant,key) -> payload
constexpr uint8_t kCountPrefix = 2;       // tenant -> int64 (merge, full count)

std::string ObjectMetaKey(std::string_view tenant, std::string_view key) {
    std::string out;
    out.reserve(1 + tenant.size() + 1 + key.size());
    out.push_back(static_cast<char>(kObjectMetaPrefix));
    out.append(tenant);
    out.push_back('\0');
    out.append(key);
    return out;
}

std::string ObjectMetaTenantPrefix(std::string_view tenant) {
    std::string out;
    out.reserve(1 + tenant.size() + 1);
    out.push_back(static_cast<char>(kObjectMetaPrefix));
    out.append(tenant);
    out.push_back('\0');
    return out;
}

std::string CountKey(std::string_view tenant) {
    std::string out;
    out.reserve(1 + tenant.size());
    out.push_back(static_cast<char>(kCountPrefix));
    out.append(tenant);
    return out;
}

std::string EncodeInt64Delta(int64_t delta) {
    std::string s(sizeof(int64_t), '\0');
    std::memcpy(s.data(), &delta, sizeof(int64_t));
    return s;
}

int64_t DecodeInt64(std::string_view v) {
    int64_t x = 0;
    if (v.size() == sizeof(int64_t)) std::memcpy(&x, v.data(), sizeof(int64_t));
    return x;
}

// AssociativeMergeOperator that sums int64 little-endian deltas, used for the
// per-tenant full count. Mirrors the 3fs MetaMergeOp USED_SIZE branch.
class Int64AddMergeOperator : public rocksdb::AssociativeMergeOperator {
   public:
    const char* Name() const override { return "Int64AddMergeOperator"; }

    bool Merge(const rocksdb::Slice& /*key*/,
               const rocksdb::Slice* existing_value,
               const rocksdb::Slice& value, std::string* new_value,
               rocksdb::Logger* /*logger*/) const override {
        int64_t base = 0;
        if (existing_value != nullptr) {
            base = DecodeInt64(std::string_view(existing_value->data(),
                                                existing_value->size()));
        }
        base += DecodeInt64(std::string_view(value.data(), value.size()));
        new_value->assign(reinterpret_cast<const char*>(&base), sizeof(int64_t));
        return true;
    }
};

}  // namespace

// PIMPL implementation holding the rocksdb handles.
struct RocksdbMetadataBackingStore::Impl {
    std::unique_ptr<rocksdb::DB> db;
    rocksdb::WriteOptions wo_async;
    rocksdb::WriteOptions wo_sync;
};

RocksdbMetadataBackingStore::RocksdbMetadataBackingStore(
    std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

RocksdbMetadataBackingStore::~RocksdbMetadataBackingStore() {
    if (impl_ && impl_->db) {
        rocksdb::FlushOptions fo;
        (void)impl_->db->Flush(fo);
    }
}

std::unique_ptr<RocksdbMetadataBackingStore> RocksdbMetadataBackingStore::Open(
    const MetadataCacheConfig& config) {
    // Recursively create the rocksdb directory (and any missing parents)
    // before opening. rocksdb's create_if_missing only makes the leaf dir; it
    // does NOT create parents, so a path like /var/lib/mooncake/metadata-cache
    // fails with "No such file or directory" when /var/lib/mooncake is absent.
    // Skip in read-only mode so a read-only open never has side effects.
    if (!config.rocksdb_read_only && !config.rocksdb_path.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(config.rocksdb_path, ec);
        if (ec) {
            LOG(ERROR) << "RocksdbMetadataBackingStore: failed to create path '"
                       << config.rocksdb_path << "': " << ec.message();
            return nullptr;
        }
    }

    rocksdb::Options db_options;
    db_options.create_if_missing = !config.rocksdb_read_only;
    db_options.merge_operator = std::make_shared<Int64AddMergeOperator>();

    rocksdb::BlockBasedTableOptions table_options;
    table_options.filter_policy.reset(
        rocksdb::NewBloomFilterPolicy(10.0, false));
    db_options.table_factory.reset(
        rocksdb::NewBlockBasedTableFactory(table_options));

    rocksdb::DB* db_raw = nullptr;
    rocksdb::Status status;
    if (config.rocksdb_read_only) {
        status = rocksdb::DB::OpenForReadOnly(db_options, config.rocksdb_path,
                                              &db_raw);
    } else {
        status = rocksdb::DB::Open(db_options, config.rocksdb_path, &db_raw);
    }
    if (!status.ok() || db_raw == nullptr) {
        LOG(ERROR) << "RocksdbMetadataBackingStore: failed to open '"
                   << config.rocksdb_path << "': " << status.ToString();
        return nullptr;
    }
    auto impl = std::make_unique<Impl>();
    impl->db.reset(db_raw);
    impl->wo_sync.sync = true;
    return std::unique_ptr<RocksdbMetadataBackingStore>(
        new RocksdbMetadataBackingStore(std::move(impl)));
}

std::optional<std::string> RocksdbMetadataBackingStore::Get(
    std::string_view tenant, std::string_view key) const {
    const std::string rkey = ObjectMetaKey(tenant, key);
    rocksdb::PinnableSlice value;
    rocksdb::ReadOptions ro;
    const rocksdb::Status status =
        impl_->db->Get(ro, impl_->db->DefaultColumnFamily(),
                       rocksdb::Slice(rkey), &value);
    if (status.IsNotFound()) return std::nullopt;
    if (!status.ok()) {
        LOG(WARNING) << "RocksdbMetadataBackingStore::Get failed: "
                     << status.ToString();
        return std::nullopt;
    }
    return std::string(value.data(), value.size());
}

void RocksdbMetadataBackingStore::Put(std::string_view tenant,
                                      std::string_view key,
                                      std::string_view payload) {
    const std::string meta_key = ObjectMetaKey(tenant, key);
    // Determine insert vs overwrite so the full-set count stays accurate.
    rocksdb::PinnableSlice existing;
    rocksdb::ReadOptions ro;
    const bool is_insert =
        !impl_->db->Get(ro, impl_->db->DefaultColumnFamily(),
                        rocksdb::Slice(meta_key), &existing)
             .ok();
    rocksdb::WriteBatch batch;
    batch.Put(rocksdb::Slice(meta_key), rocksdb::Slice(payload));
    if (is_insert) {
        batch.Merge(rocksdb::Slice(CountKey(tenant)),
                    rocksdb::Slice(EncodeInt64Delta(+1)));
    }
    const rocksdb::Status status = impl_->db->Write(impl_->wo_async, &batch);
    if (!status.ok()) {
        LOG(WARNING) << "RocksdbMetadataBackingStore::Put failed: "
                     << status.ToString();
    }
}

void RocksdbMetadataBackingStore::Erase(std::string_view tenant,
                                        std::string_view key) {
    const std::string meta_key = ObjectMetaKey(tenant, key);
    // Only decrement the count if the key actually existed (erase of an absent
    // key must not corrupt the full-set count). Symmetric with Put's insert
    // check.
    rocksdb::PinnableSlice existing;
    rocksdb::ReadOptions ro;
    const bool was_present =
        impl_->db->Get(ro, impl_->db->DefaultColumnFamily(),
                       rocksdb::Slice(meta_key), &existing)
            .ok();
    rocksdb::WriteBatch batch;
    batch.Delete(rocksdb::Slice(meta_key));
    if (was_present) {
        batch.Merge(rocksdb::Slice(CountKey(tenant)),
                    rocksdb::Slice(EncodeInt64Delta(-1)));
    }
    const rocksdb::Status status = impl_->db->Write(impl_->wo_async, &batch);
    if (!status.ok()) {
        LOG(WARNING) << "RocksdbMetadataBackingStore::Erase failed: "
                     << status.ToString();
    }
}

size_t RocksdbMetadataBackingStore::ScanTenant(std::string_view tenant,
                                               const ScanFn& fn) const {
    if (!fn) return 0;
    const std::string prefix = ObjectMetaTenantPrefix(tenant);
    rocksdb::ReadOptions ro;
    ro.readahead_size = 4 * 1024 * 1024;  // 4 MiB, as 3fs (rocksdb.rs:93)
    std::unique_ptr<rocksdb::Iterator> it(impl_->db->NewIterator(ro));
    size_t count = 0;
    for (it->Seek(rocksdb::Slice(prefix)); it->Valid(); it->Next()) {
        const rocksdb::Slice k = it->key();
        if (!k.starts_with(rocksdb::Slice(prefix))) break;
        const rocksdb::Slice v = it->value();
        const auto user_key = std::string_view(k.data() + prefix.size(),
                                               k.size() - prefix.size());
        if (!fn(user_key, std::string_view(v.data(), v.size()))) break;
        ++count;
    }
    if (!it->status().ok()) {
        LOG(WARNING) << "RocksdbMetadataBackingStore::ScanTenant iterator error: "
                     << it->status().ToString();
    }
    return count;
}

size_t RocksdbMetadataBackingStore::Count(std::string_view tenant) const {
    rocksdb::PinnableSlice value;
    rocksdb::ReadOptions ro;
    const rocksdb::Status status =
        impl_->db->Get(ro, impl_->db->DefaultColumnFamily(),
                       rocksdb::Slice(CountKey(tenant)), &value);
    if (status.IsNotFound() || !status.ok()) return 0;
    return static_cast<size_t>(DecodeInt64(
        std::string_view(value.data(), value.size())));
}

}  // namespace mooncake::route
