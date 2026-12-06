#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "vanity_pattern.h"

// Forward declarations keep the OpenSSL headers out of this header
struct evp_pkey_st;
using EVP_PKEY = evp_pkey_st;
struct evp_pkey_ctx_st;
using EVP_PKEY_CTX = evp_pkey_ctx_st;

inline constexpr size_t kEd25519KeySize = 32;
// Constant start of an SHA-256 fingerprint, as printed by ssh-keygen -l
inline constexpr std::string_view kFingerprintSha256Prefix = "SHA256:";

// The ML-DSA-44 half of an ssh-mldsa44-ed25519 key (draft-ietf-sshm-composite-sigs),
// generated once and shared read-only by every candidate of a search, which
// varies only the Ed25519 half. Must outlive the generators that use it.
class Mldsa44Key {
   public:
    // Size of public_blob_prefix()
    static constexpr size_t kPublicBlobPrefixSize = 1339;

    // Generate a fresh random key; throws std::runtime_error if OpenSSL does
    // not provide ML-DSA-44 or the key cannot be generated
    Mldsa44Key();
    ~Mldsa44Key();
    Mldsa44Key(const Mldsa44Key&) = delete;
    Mldsa44Key& operator=(const Mldsa44Key&) = delete;

    // The SSH public key blob up to the Ed25519 public key that completes it:
    // string "ssh-mldsa44-ed25519", then the length of the composite public
    // key and its first part, the ML-DSA-44 public key
    [[nodiscard]] std::string_view public_blob_prefix() const { return public_blob_prefix_; }

   private:
    friend class SSHKeyGenerator;

    // The FIPS 204 KeyGen_internal seed, the form in which OpenSSH stores the
    // ML-DSA-44 private key
    static constexpr size_t kSeedSize = 32;
    std::array<unsigned char, kSeedSize> seed_{};
    std::string public_blob_prefix_;
};

struct VanityResult {
    bool found = false;
    std::string public_key_ssh;
    std::string fingerprint_sha256;
    std::string private_key_openssh;
    uint64_t attempts = 0;
};

// An Ed25519 key pair with lazily cached SSH encodings. Given an ML-DSA-44
// key, the pair is the Ed25519 half of an ssh-mldsa44-ed25519 key and the
// public key, fingerprint and private key encode the complete hybrid key.
class SSHKeyGenerator {
   public:
    explicit SSHKeyGenerator(const Mldsa44Key* hybrid = nullptr) : hybrid_(hybrid) {}
    ~SSHKeyGenerator();
    SSHKeyGenerator(const SSHKeyGenerator&) = delete;
    SSHKeyGenerator& operator=(const SSHKeyGenerator&) = delete;

    // Generate a fresh random key pair
    [[gnu::hot]] bool generate_ed25519_key();

    // Load a key pair from a raw Ed25519 seed
    bool load_from_seed(std::span<const unsigned char, kEd25519KeySize> seed);

    // Copy the raw Ed25519 public key into out
    [[nodiscard]] bool get_raw_public_key(std::span<unsigned char, kEd25519KeySize> out) const;

    // Public key as "ssh-ed25519 <base64>" or "ssh-mldsa44-ed25519 <base64>"
    [[gnu::hot, nodiscard]] const std::string& get_public_key_ssh() const;

    // Fingerprint of the public key as "SHA256:<unpadded base64>"
    [[gnu::hot, nodiscard]] const std::string& get_fingerprint_sha256() const;

    // Private key in OpenSSH format; empty if the key could not be serialized
    [[nodiscard]] const std::string& get_private_key_openssh() const;

    // Check whether the public key and its fingerprint match the criteria. For
    // case-insensitive matching the criteria must be lower-cased
    // (VanityCriteria::lowercased). Public key patterns describe ssh-ed25519
    // keys and never match a hybrid key. Throws std::runtime_error if the
    // public key or fingerprint the criteria need cannot be computed.
    [[gnu::hot, nodiscard]] bool matches(const VanityCriteria& criteria) const;

    // Multi-threaded vanity search; num_threads <= 0 uses the hardware
    // concurrency. With hybrid, searches for the Ed25519 half of an
    // ssh-mldsa44-ed25519 key, which takes only fingerprint patterns. Throws
    // std::invalid_argument for public key patterns with hybrid, and
    // std::runtime_error if a key cannot be generated or encoded.
    static VanityResult generate_vanity_key(
        const VanityCriteria& criteria,
        int num_threads = 0,
        std::atomic<bool>* stop_flag = nullptr,
        std::atomic<uint64_t>* total_attempts = nullptr,
        const Mldsa44Key* hybrid = nullptr
    );

   private:
    const Mldsa44Key* hybrid_;
    EVP_PKEY* private_key_ = nullptr;
    EVP_PKEY_CTX* keygen_ctx_ = nullptr;
    mutable std::string cached_public_key_ssh_;
    mutable std::string cached_fingerprint_sha256_;
    mutable std::string cached_private_key_openssh_;

    // Take ownership of key, replacing the current one
    void reset_key(EVP_PKEY* key);

    // "ssh-ed25519" or "ssh-mldsa44-ed25519"
    std::string_view algorithm_name() const;

    // RFC 4253 public key blob: string <algorithm name>, string <public key>,
    // where the public key is the 32 Ed25519 bytes, or for a hybrid key the
    // ML-DSA-44 public key followed by them; empty on failure
    std::string public_key_blob() const;
    std::string public_key_to_ssh() const;
    std::string fingerprint_to_sha256() const;
    std::string private_key_to_openssh() const;

    // Search loop of one thread; the criteria must already be in matcher
    // form. Throws if a key cannot be generated or encoded.
    static void worker_thread(
        const VanityCriteria& criteria,
        const Mldsa44Key* hybrid,
        std::atomic<bool>* found,
        std::atomic<bool>* stop_flag,
        std::atomic<uint64_t>* total_attempts,
        VanityResult* result
    );
};
