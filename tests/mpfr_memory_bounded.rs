//! Regression test: MPFR arithmetic must free its temporaries.
//!
//! `MpfrFloat` used to be a `Copy` handle into a thread-local, append-only
//! arena of `rug::Float`s. Every arithmetic result pushed a new entry and
//! nothing was ever freed, so a long-running solve grew without bound
//! (an 81-variable SDP grew ~300 MB/s and was OOM-killed). This test runs a
//! few million MPFR operations in a loop and checks that the process's
//! resident set size stays bounded.
//!
//! It is its own integration-test binary, with one test, so that no other
//! test allocates in the same process while it measures.
//!
//! Sizing: at the 167-bit default precision one leaked value cost ~70 bytes
//! (32-byte `rug::Float` + 24 bytes of limbs + allocator overhead). 4*10^6
//! operations would therefore leak ~280 MB under the old arena; the bound
//! below is 64 MB.

#![cfg(all(feature = "mpfr", target_os = "linux"))]

use clarabel::algebra::*;

/// Resident set size in bytes, from /proc/self/statm (second field, pages).
fn rss_bytes() -> u64 {
    let s = std::fs::read_to_string("/proc/self/statm").expect("read /proc/self/statm");
    let pages: u64 = s.split_whitespace().nth(1).unwrap().parse().unwrap();
    pages * 4096
}

#[test]
fn mpfr_arithmetic_memory_is_bounded() {
    const N: usize = 1_000_000; // 4 ops per iteration -> 4*10^6 ops

    // warm up allocator and thread-locals
    let mut acc = MpfrFloat::from(1i64);
    let step = MpfrFloat::from(3i64).recip();
    for _ in 0..1000 {
        acc = acc.clone() * step.clone() + step.clone();
    }

    let before = rss_bytes();
    let one = MpfrFloat::from(1i64);
    for _ in 0..N {
        // x <- (acc*step + 1 - step) / (1 + step): stays bounded in value
        let num = acc.clone() * step.clone() + one.clone() - step.clone();
        acc = num / (one.clone() + step.clone());
    }
    let after = rss_bytes();

    let grown = after.saturating_sub(before);
    assert!(
        grown < 64 * 1024 * 1024,
        "RSS grew by {} MB over 4e6 MPFR ops; temporaries are not being freed",
        grown / (1024 * 1024)
    );
    // keep the result live so the loop cannot be optimised away
    assert!(acc.is_finite());
}
