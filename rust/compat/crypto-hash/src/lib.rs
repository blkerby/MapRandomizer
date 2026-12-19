use sha2::{Digest, Sha256};
use md5::Md5;

#[derive(Clone, Copy, Debug)]
pub enum Algorithm {
    MD5,
    SHA256,
}

pub fn digest(algorithm: Algorithm, data: &[u8]) -> Vec<u8> {
    match algorithm {
        Algorithm::MD5 => Md5::digest(data).to_vec(),
        Algorithm::SHA256 => Sha256::digest(data).to_vec(),
    }
}

pub fn hex_digest(algorithm: Algorithm, data: &[u8]) -> String {
    hex::encode(digest(algorithm, data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn md5_compatibility() {
        assert_eq!(
            hex_digest(Algorithm::MD5, b"abc"),
            "900150983cd24fb0d6963f7d28e17f72"
        );
        assert_eq!(
            hex_digest(Algorithm::MD5, b""),
            "d41d8cd98f00b204e9800998ecf8427e"
        );
    }

    #[test]
    fn sha256_compatibility() {
        assert_eq!(
            hex_digest(Algorithm::SHA256, b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_digest(Algorithm::SHA256, b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }
}
