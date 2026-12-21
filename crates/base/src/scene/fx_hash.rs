//! The deterministic 0..1 scatter hash `fxHash01` serves (FNV-1a over UTF-16 code units, then one avalanche).

/// The web FX seed is FNV-1a over JavaScript UTF-16 code units, then one avalanche.
pub fn fx_hash01(seed: &str, salt: u32) -> f64 {
    let mut hash = 2_166_136_261u32 ^ salt;
    for unit in seed.encode_utf16() {
        hash ^= u32::from(unit);
        hash = hash.wrapping_mul(16_777_619);
    }
    hash ^= hash >> 13;
    hash = hash.wrapping_mul(1_274_126_177);
    hash ^= hash >> 16;
    f64::from(hash) / 4_294_967_296.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fx_hash_matches_utf16_seed_contract() {
        assert_eq!(fx_hash01("", 0), 0.24220648407936096);
        assert!(fx_hash01("💥", 2) >= 0.0 && fx_hash01("💥", 2) < 1.0);
    }
}
