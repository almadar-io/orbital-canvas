//! Maps keyed by an allocation's address (`Arc::as_ptr as usize`), which every per-drawable memo of a scene uses: a
//! multiplicative hash of the address, since the key is already unique and SipHash's resistance buys nothing here.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// A hasher for one `usize` address.
#[derive(Default, Clone, Copy)]
pub struct AddressHasher(u64);

impl Hasher for AddressHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(b)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }

    fn write_usize(&mut self, at: usize) {
        self.0 = (at as u64 ^ self.0).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

/// A map from an allocation's address.
pub type AddressMap<V> = HashMap<usize, V, BuildHasherDefault<AddressHasher>>;

/// An empty [`AddressMap`] with room for `n` entries.
pub fn address_map<V>(n: usize) -> AddressMap<V> {
    AddressMap::with_capacity_and_hasher(n, BuildHasherDefault::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::BuildHasher;

    #[test]
    fn neighbouring_allocations_spread_over_the_high_bits_and_equal_keys_hash_equal() {
        let build = BuildHasherDefault::<AddressHasher>::default();
        let tops: std::collections::HashSet<u64> = (0..256usize).map(|n| build.hash_one(0x1000 + n * 16) >> 57).collect();
        assert!(tops.len() > 100, "addresses 16 bytes apart land in many of the 128 top-bit buckets: {}", tops.len());
        assert_eq!(build.hash_one(0x2040usize), build.hash_one(0x2040usize));
        let mut map: AddressMap<&str> = address_map(4);
        map.insert(0x10, "a");
        map.insert(0x20, "b");
        assert_eq!((map.get(&0x10), map.get(&0x20), map.get(&0x30)), (Some(&"a"), Some(&"b"), None), "control: it is a map");
    }
}
