#include "ssh_key_generator.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <pthread.h>
#include <sched.h>

#include <openssl/crypto.h>
#include <openssl/evp.h>
#include <openssl/opensslv.h>
#include <openssl/rand.h>

// ML-DSA-44 is only reachable through the provider API of OpenSSL 3, while
// Ed25519 keys need no more than OpenSSL 1.1.1
#if OPENSSL_VERSION_NUMBER >= 0x30000000L
#define VANISSH_OPENSSL_PROVIDERS
#endif

#include "base64_encoder.h"

namespace {

constexpr std::string_view kEd25519AlgorithmName = "ssh-ed25519";
constexpr std::string_view kMldsa44Ed25519AlgorithmName = "ssh-mldsa44-ed25519";
constexpr size_t kMldsa44PublicKeySize = 1312;
constexpr size_t kPrivateKeyCharsPerLine = 70;
constexpr std::string_view kOpenSshKeyMagic = "openssh-key-v1";  // followed by a NUL
constexpr size_t kOpenSshNoneCipherBlockSize = 8;

// Keys generated per thread between updates of the shared counter and flags
constexpr uint64_t kCheckInterval = 5000;

// RFC 4251 encodings used by the SSH key formats
void put_uint32(std::string& out, uint32_t value) {
    const uint32_t big_endian = htonl(value);
    out.append(reinterpret_cast<const char*>(&big_endian), sizeof(big_endian));
}

void put_string(std::string& out, std::span<const unsigned char> data) {
    put_uint32(out, static_cast<uint32_t>(data.size()));
    out.append(reinterpret_cast<const char*>(data.data()), data.size());
}

void put_string(std::string& out, std::string_view data) {
    put_uint32(out, static_cast<uint32_t>(data.size()));
    out.append(data);
}

std::span<const unsigned char> as_bytes(std::string_view s) {
    return {reinterpret_cast<const unsigned char*>(s.data()), s.size()};
}

static_assert(
    Mldsa44Key::kPublicBlobPrefixSize ==
    4 + kMldsa44Ed25519AlgorithmName.size() + 4 + kMldsa44PublicKeySize
);

std::string mldsa44_unavailable_message() {
    return std::string("ML-DSA-44 is not available in ") + OpenSSL_version(OPENSSL_VERSION) +
           "; mldsa44-ed25519 keys need OpenSSL 3.5 or newer with ML-DSA-44 enabled";
}

#ifdef VANISSH_OPENSSL_PROVIDERS
struct PkeyDeleter {
    void operator()(EVP_PKEY* key) const { EVP_PKEY_free(key); }
};
struct PkeyCtxDeleter {
    void operator()(EVP_PKEY_CTX* ctx) const { EVP_PKEY_CTX_free(ctx); }
};
using PkeyPtr = std::unique_ptr<EVP_PKEY, PkeyDeleter>;
using PkeyCtxPtr = std::unique_ptr<EVP_PKEY_CTX, PkeyCtxDeleter>;

// Reads a key parameter of exactly out.size() bytes
bool get_octet_param(const EVP_PKEY* key, const char* name, std::span<unsigned char> out) {
    size_t length = 0;
    return EVP_PKEY_get_octet_string_param(key, name, out.data(), out.size(), &length) == 1 &&
           length == out.size();
}
#endif

// Checks text against the pattern; for case-insensitive matching the pattern
// must be lower-cased
[[gnu::hot]] bool matches_text(
    std::string_view text,
    const VanityTarget& target,
    const VanityPattern& pattern,
    bool case_insensitive
) {
    if (text.size() != target.length) [[unlikely]] {
        return false;
    }

    const auto equals = [case_insensitive](std::string_view part, std::string_view wanted) {
        if (!case_insensitive) {
            return part == wanted;
        }
        for (size_t i = 0; i < wanted.size(); ++i) {
            if (std::tolower(static_cast<unsigned char>(part[i])) != wanted[i]) {
                return false;
            }
        }
        return true;
    };

    if (!pattern.prefix.empty()) {
        if (text.size() < target.prefix_offset + pattern.prefix.size()) [[unlikely]] {
            return false;
        }
        if (!equals(text.substr(target.prefix_offset, pattern.prefix.size()), pattern.prefix))
            [[likely]] {
            return false;
        }
    }

    if (!pattern.suffix.empty()) {
        if (text.size() < pattern.suffix.size()) [[unlikely]] {
            return false;
        }
        if (!equals(text.substr(text.size() - pattern.suffix.size()), pattern.suffix)) [[likely]] {
            return false;
        }
    }

    if (!pattern.contains.empty()) {
        if (!case_insensitive) {
            return text.contains(pattern.contains);
        }
        // Reused per thread so the common miss path does not allocate
        thread_local std::string lowered;
        lowered.resize(text.size());
        std::transform(text.begin(), text.end(), lowered.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return lowered.contains(pattern.contains);
    }

    return true;
}

}  // namespace

Mldsa44Key::Mldsa44Key() {
#ifdef VANISSH_OPENSSL_PROVIDERS
    const PkeyCtxPtr ctx(EVP_PKEY_CTX_new_from_name(nullptr, "ML-DSA-44", nullptr));
    if (ctx == nullptr) {
        throw std::runtime_error(mldsa44_unavailable_message());
    }
    EVP_PKEY* generated = nullptr;
    if (EVP_PKEY_keygen_init(ctx.get()) <= 0 || EVP_PKEY_keygen(ctx.get(), &generated) <= 0) {
        throw std::runtime_error("Could not generate an ML-DSA-44 key");
    }
    const PkeyPtr key(generated);

    std::array<unsigned char, kMldsa44PublicKeySize> public_key{};
    if (!get_octet_param(key.get(), "pub", public_key)) {
        throw std::runtime_error("Could not export the ML-DSA-44 public key");
    }
    public_blob_prefix_.reserve(kPublicBlobPrefixSize);
    put_string(public_blob_prefix_, kMldsa44Ed25519AlgorithmName);
    put_uint32(public_blob_prefix_, static_cast<uint32_t>(kMldsa44PublicKeySize + kEd25519KeySize));
    public_blob_prefix_.append(reinterpret_cast<const char*>(public_key.data()), public_key.size());

    // Exported last: the destructor that cleanses it does not run if the
    // constructor throws
    if (!get_octet_param(key.get(), "seed", seed_)) {
        OPENSSL_cleanse(seed_.data(), seed_.size());
        throw std::runtime_error("Could not export the ML-DSA-44 key seed");
    }
#else
    throw std::runtime_error(mldsa44_unavailable_message());
#endif
}

Mldsa44Key::~Mldsa44Key() {
    OPENSSL_cleanse(seed_.data(), seed_.size());
}

SSHKeyGenerator::~SSHKeyGenerator() {
    EVP_PKEY_free(private_key_);
    EVP_PKEY_CTX_free(keygen_ctx_);
}

void SSHKeyGenerator::reset_key(EVP_PKEY* key) {
    EVP_PKEY_free(private_key_);
    private_key_ = key;
    cached_public_key_ssh_.clear();
    cached_fingerprint_sha256_.clear();
    cached_private_key_openssh_.clear();
}

bool SSHKeyGenerator::generate_ed25519_key() {
    // The context is reusable, so it is created once per generator
    if (keygen_ctx_ == nullptr) [[unlikely]] {
        keygen_ctx_ = EVP_PKEY_CTX_new_id(EVP_PKEY_ED25519, nullptr);
        if (keygen_ctx_ == nullptr || EVP_PKEY_keygen_init(keygen_ctx_) <= 0) {
            EVP_PKEY_CTX_free(keygen_ctx_);
            keygen_ctx_ = nullptr;
            return false;
        }
    }

    EVP_PKEY* key = nullptr;
    if (EVP_PKEY_keygen(keygen_ctx_, &key) <= 0) [[unlikely]] {
        return false;
    }
    reset_key(key);
    return true;
}

bool SSHKeyGenerator::load_from_seed(std::span<const unsigned char, kEd25519KeySize> seed) {
    EVP_PKEY* key =
        EVP_PKEY_new_raw_private_key(EVP_PKEY_ED25519, nullptr, seed.data(), seed.size());
    if (key == nullptr) {
        return false;
    }
    reset_key(key);
    return true;
}

bool SSHKeyGenerator::get_raw_public_key(std::span<unsigned char, kEd25519KeySize> out) const {
    if (private_key_ == nullptr) {
        return false;
    }
    size_t length = out.size();
    return EVP_PKEY_get_raw_public_key(private_key_, out.data(), &length) == 1 &&
           length == out.size();
}

const std::string& SSHKeyGenerator::get_public_key_ssh() const {
    if (cached_public_key_ssh_.empty()) [[unlikely]] {
        cached_public_key_ssh_ = public_key_to_ssh();
    }
    return cached_public_key_ssh_;
}

const std::string& SSHKeyGenerator::get_fingerprint_sha256() const {
    if (cached_fingerprint_sha256_.empty()) [[unlikely]] {
        cached_fingerprint_sha256_ = fingerprint_to_sha256();
    }
    return cached_fingerprint_sha256_;
}

const std::string& SSHKeyGenerator::get_private_key_openssh() const {
    if (cached_private_key_openssh_.empty()) {
        cached_private_key_openssh_ = private_key_to_openssh();
    }
    return cached_private_key_openssh_;
}

std::string SSHKeyGenerator::public_key_blob() const {
    std::array<unsigned char, kEd25519KeySize> public_key{};
    if (!get_raw_public_key(public_key)) {
        return "";
    }
    std::string blob;
    if (hybrid_ != nullptr) {
        // The prefix ends with the length and first part of the composite
        // public key, which the Ed25519 public key completes
        blob.reserve(Mldsa44Key::kPublicBlobPrefixSize + kEd25519KeySize);
        blob.append(hybrid_->public_blob_prefix());
        blob.append(reinterpret_cast<const char*>(public_key.data()), public_key.size());
    } else {
        put_string(blob, kEd25519AlgorithmName);
        put_string(blob, public_key);
    }
    return blob;
}

std::string_view SSHKeyGenerator::algorithm_name() const {
    return hybrid_ != nullptr ? kMldsa44Ed25519AlgorithmName : kEd25519AlgorithmName;
}

std::string SSHKeyGenerator::public_key_to_ssh() const {
    const std::string blob = public_key_blob();
    if (blob.empty()) {
        return "";
    }
    return std::string(algorithm_name()) + ' ' + base64::encode(as_bytes(blob));
}

// The fingerprint is the SHA-256 of the same blob the public key line encodes
std::string SSHKeyGenerator::fingerprint_to_sha256() const {
    const std::string blob = public_key_blob();
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int length = 0;
    if (blob.empty() ||
        EVP_Digest(blob.data(), blob.size(), digest.data(), &length, EVP_sha256(), nullptr) != 1) {
        return "";
    }
    return std::string(kFingerprintSha256Prefix) +
           base64::encode_unpadded(std::span(digest).first(length));
}

// Serializes the key in OpenSSH's own private key format (PROTOCOL.key in the
// OpenSSH sources), unencrypted, as ssh-keygen would write it.
std::string SSHKeyGenerator::private_key_to_openssh() const {
    const std::string public_blob = public_key_blob();
    if (public_blob.empty()) {
        return "";
    }

    std::array<unsigned char, kEd25519KeySize> seed{};
    std::array<unsigned char, kEd25519KeySize> public_key{};
    size_t seed_length = seed.size();
    if (private_key_ == nullptr ||
        EVP_PKEY_get_raw_private_key(private_key_, seed.data(), &seed_length) != 1 ||
        seed_length != seed.size() || !get_raw_public_key(public_key)) {
        return "";
    }

    // Both copies of the check value must match for the key to be accepted
    uint32_t check = 0;
    if (RAND_bytes(reinterpret_cast<unsigned char*>(&check), sizeof(check)) != 1) {
        return "";
    }

    // OpenSSH stores the Ed25519 private key as the 64 bytes seed || public
    // key, and the ssh-mldsa44-ed25519 one as ML-DSA-44 seed || Ed25519 seed
    static_assert(Mldsa44Key::kSeedSize == kEd25519KeySize);
    std::array<unsigned char, 2 * kEd25519KeySize> secret{};
    if (hybrid_ != nullptr) {
        std::copy(hybrid_->seed_.begin(), hybrid_->seed_.end(), secret.begin());
        std::copy(seed.begin(), seed.end(), secret.begin() + Mldsa44Key::kSeedSize);
    } else {
        std::copy(seed.begin(), seed.end(), secret.begin());
        std::copy(public_key.begin(), public_key.end(), secret.begin() + kEd25519KeySize);
    }

    std::string private_section;
    put_uint32(private_section, check);
    put_uint32(private_section, check);
    // The key type and public key, encoded as in the public key blob
    private_section += public_blob;
    put_string(private_section, secret);
    put_string(private_section, std::string_view());  // comment
    for (unsigned char pad = 1; private_section.size() % kOpenSshNoneCipherBlockSize != 0; ++pad) {
        private_section += static_cast<char>(pad);
    }

    std::string blob(kOpenSshKeyMagic);
    blob += '\0';
    put_string(blob, "none");              // cipher
    put_string(blob, "none");              // kdf
    put_string(blob, std::string_view());  // kdf options
    put_uint32(blob, 1);                   // number of keys
    put_string(blob, public_blob);
    put_string(blob, private_section);

    OPENSSL_cleanse(seed.data(), seed.size());
    OPENSSL_cleanse(secret.data(), secret.size());

    const std::string body = base64::encode(as_bytes(blob));
    std::string result = "-----BEGIN OPENSSH PRIVATE KEY-----\n";
    for (size_t i = 0; i < body.size(); i += kPrivateKeyCharsPerLine) {
        result.append(body, i, kPrivateKeyCharsPerLine).append("\n");
    }
    result += "-----END OPENSSH PRIVATE KEY-----\n";
    return result;
}

bool SSHKeyGenerator::matches(const VanityCriteria& criteria) const {
    // The key is checked first: the fingerprint costs an extra hash, so with a
    // key pattern it is only computed for the keys that pass
    if (!criteria.key.empty()) [[likely]] {
        const std::string_view ssh_key = get_public_key_ssh();
        const size_t name_size = algorithm_name().size();
        if (ssh_key.size() <= name_size) [[unlikely]] {
            throw std::runtime_error("Could not encode the public key");
        }
        const std::string_view key = ssh_key.substr(name_size + 1);
        if (!matches_text(key, kKeyTarget, criteria.key, criteria.case_insensitive)) [[likely]] {
            return false;
        }
    }

    if (!criteria.fingerprint.empty()) {
        const std::string_view fingerprint = get_fingerprint_sha256();
        if (fingerprint.size() <= kFingerprintSha256Prefix.size()) [[unlikely]] {
            throw std::runtime_error("Could not compute the public key fingerprint");
        }
        const std::string_view digest = fingerprint.substr(kFingerprintSha256Prefix.size());
        if (!matches_text(
                digest, kFingerprintTarget, criteria.fingerprint, criteria.case_insensitive
            )) [[likely]] {
            return false;
        }
    }

    return true;
}

VanityResult SSHKeyGenerator::generate_vanity_key(
    const VanityCriteria& criteria,
    int num_threads,
    std::atomic<bool>* stop_flag,
    std::atomic<uint64_t>* total_attempts,
    const Mldsa44Key* hybrid
) {
    if (hybrid != nullptr && !criteria.key.empty()) {
        throw std::invalid_argument("mldsa44-ed25519 keys support only fingerprint patterns");
    }

    if (num_threads <= 0) {
        num_threads = static_cast<int>(std::thread::hardware_concurrency());
        if (num_threads <= 0) {
            num_threads = 4;
        }
    }

    std::atomic<bool> found(false);
    std::atomic<bool> local_stop_flag(false);
    std::atomic<uint64_t> local_attempts(0);
    if (stop_flag == nullptr) {
        stop_flag = &local_stop_flag;
    }
    if (total_attempts == nullptr) {
        total_attempts = &local_attempts;
    }

    // Converted once here rather than in every match
    const VanityCriteria search_criteria =
        criteria.case_insensitive ? criteria.lowercased() : criteria;

    VanityResult result;
    std::mutex error_mutex;
    std::exception_ptr error;
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(num_threads));

    for (int i = 0; i < num_threads; ++i) {
        threads.emplace_back([=, &search_criteria, &found, &result, &error_mutex, &error]() {
            // Pin each worker to a core to reduce context switching; failure is harmless
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            CPU_SET(static_cast<unsigned int>(i) % std::thread::hardware_concurrency(), &cpuset);
            pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);

            try {
                worker_thread(search_criteria, hybrid, &found, stop_flag, total_attempts, &result);
            } catch (...) {
                const std::lock_guard lock(error_mutex);
                if (!error) {
                    error = std::current_exception();
                }
                found.store(true);  // stops the other workers
            }
        });
    }

    for (auto& thread : threads) {
        thread.join();
    }
    if (error) {
        std::rethrow_exception(error);
    }

    result.attempts = total_attempts->load();
    return result;
}

void SSHKeyGenerator::worker_thread(
    const VanityCriteria& criteria,
    const Mldsa44Key* hybrid,
    std::atomic<bool>* found,
    std::atomic<bool>* stop_flag,
    std::atomic<uint64_t>* total_attempts,
    VanityResult* result
) {
    SSHKeyGenerator generator(hybrid);
    bool done = false;

    while (!done && !found->load(std::memory_order_relaxed) &&
           !stop_flag->load(std::memory_order_relaxed)) {
        // The shared counter and flags are only touched once per batch
        uint64_t attempts = 0;
        for (uint64_t i = 0; i < kCheckInterval && !done; ++i) {
            if (!generator.generate_ed25519_key()) [[unlikely]] {
                throw std::runtime_error("Could not generate an Ed25519 key");
            }
            ++attempts;

            if (generator.matches(criteria)) [[unlikely]] {
                bool expected = false;
                if (found->compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                    // First to find a match: the expensive encodings happen only here
                    result->found = true;
                    result->public_key_ssh = generator.get_public_key_ssh();
                    result->fingerprint_sha256 = generator.get_fingerprint_sha256();
                    result->private_key_openssh = generator.get_private_key_openssh();
                }
                done = true;
            }
        }
        total_attempts->fetch_add(attempts, std::memory_order_relaxed);
    }
}
