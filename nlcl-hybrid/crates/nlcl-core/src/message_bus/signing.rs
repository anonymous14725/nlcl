use ed25519_dalek::{Signature, Signer, SigningKey as DalekSigningKey, Verifier, VerifyingKey as DalekVerifyingKey};
use rand::rngs::OsRng;
use crate::error::{NlclError, Result};

pub type SigningKey = DalekSigningKey;
pub type VerifyingKey = DalekVerifyingKey;

pub fn generate_signing_key() -> SigningKey {
    SigningKey::generate(&mut OsRng)
}

pub fn sign(key: &SigningKey, bytes: &[u8]) -> Vec<u8> {
    key.sign(bytes).to_bytes().to_vec()
}

pub fn verify(vk: &VerifyingKey, bytes: &[u8], sig: &[u8]) -> Result<()> {
    let sig_arr: [u8; 64] = sig.try_into().map_err(|_| NlclError::SignatureInvalid)?;
    let signature = Signature::from_bytes(&sig_arr);
    vk.verify(bytes, &signature).map_err(|_| NlclError::SignatureInvalid)
}
