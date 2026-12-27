//! Public game UID and session-seed candidates from a verified login response.
//!
//! The current login wire layout was reviewed at
//! https://github.com/MeChen618/AstaPS/blob/d763a4a928fdac7c67cf18a4921845124cbeeaec/src/main/proto/GetPlayerTokenRsp.proto
//! This is a protocol-field check, not a game-version gate. Future releases
//! that keep this layout continue to work without changing a version constant.
//! Account UID (field 6) and game UID (field 9) are different identifiers.
//! Never infer identity from PacketHead.user_id or arbitrary large integers.
//! Key IDs 4 and 5 are transport keys accepted by the same reviewed login layout.
//! Older login layouts are deliberately not accepted by this live-capture sidecar.
use base64::{Engine, prelude::BASE64_STANDARD};
use protobuf::{Message, UnknownValueRef};
use rsa::{Pkcs1v15Encrypt, RsaPrivateKey};

use crate::r#gen::protos::Unk;

#[derive(Clone, Copy)]
struct LoginSchema {
    uid_field: u32,
    retcode_field: u32,
    key_id_field: u32,
    server_rand_key_field: u32,
}

const LOGIN_SCHEMA: LoginSchema = LoginSchema {
    uid_field: 9,
    retcode_field: 11,
    key_id_field: 551,
    server_rand_key_field: 253,
};

fn token_login_with_schema(
    message: &Unk,
    rsa_keys: &[RsaPrivateKey],
    schema: LoginSchema,
) -> Option<(u32, u64)> {
    let mut uid = None;
    let mut retcode = None;
    let mut key_id = None;
    let mut server_rand_key = None;
    for (field, value) in message.unknown_fields().iter() {
        if field == schema.uid_field {
            match value {
                UnknownValueRef::Varint(value) if uid.is_none() => uid = Some(value),
                _ => return None,
            }
        } else if field == schema.retcode_field {
            match value {
                UnknownValueRef::Varint(value) if retcode.is_none() => retcode = Some(value),
                _ => return None,
            }
        } else if field == schema.key_id_field {
            match value {
                UnknownValueRef::Varint(value) if key_id.is_none() => key_id = Some(value),
                _ => return None,
            }
        } else if field == schema.server_rand_key_field {
            match value {
                UnknownValueRef::LengthDelimited(value) if server_rand_key.is_none() => {
                    server_rand_key = Some(value);
                }
                _ => return None,
            }
        }
    }
    if retcode.unwrap_or(0) != 0 || !matches!(key_id, Some(4 | 5)) {
        return None;
    }
    let uid = u32::try_from(uid?).ok().filter(|uid| *uid >= 100_000_000)?;
    let encrypted = BASE64_STANDARD.decode(server_rand_key?).ok()?;
    // Verify this specific schema field, not a different RSA-shaped value in
    // the message. Only the verified seed candidate leaves this module.
    rsa_keys.iter().find_map(|key| {
        let decrypted = key.decrypt(Pkcs1v15Encrypt, &encrypted).ok()?;
        let seed: [u8; 8] = decrypted.try_into().ok()?;
        Some((uid, u64::from_be_bytes(seed)))
    })
}

pub(crate) fn token_login(data: &[u8], rsa_keys: &[RsaPrivateKey]) -> Option<(u32, u64)> {
    let message = Unk::parse_from_bytes(data).ok()?;
    token_login_with_schema(&message, rsa_keys, LOGIN_SCHEMA)
}

#[cfg(test)]
mod tests {
    use super::*;
    use protobuf::CodedOutputStream;
    use rsa::{RsaPublicKey, pkcs1::DecodeRsaPrivateKey, rand_core::OsRng};

    fn key_5() -> RsaPrivateKey {
        RsaPrivateKey::from_pkcs1_pem(include_str!("../keys/private_key_5.pem")).unwrap()
    }

    fn key_4() -> RsaPrivateKey {
        RsaPrivateKey::from_pkcs1_pem(include_str!("../keys/private_key_4.pem")).unwrap()
    }

    fn current_login_token_with_key(
        key: &RsaPrivateKey,
        key_id: u32,
        uid: u64,
        retcode: u32,
        seed_field: u32,
        seed: u64,
    ) -> Vec<u8> {
        let encrypted = RsaPublicKey::from(key)
            .encrypt(&mut OsRng, Pkcs1v15Encrypt, &seed.to_be_bytes())
            .unwrap();
        let mut body = Vec::new();
        let mut out = CodedOutputStream::vec(&mut body);
        out.write_string(6, "900000002").unwrap(); // HoYoverse account ID, not game UID.
        out.write_uint64(LOGIN_SCHEMA.uid_field, uid).unwrap();
        out.write_uint32(LOGIN_SCHEMA.retcode_field, retcode)
            .unwrap();
        out.write_uint32(LOGIN_SCHEMA.key_id_field, key_id).unwrap();
        out.write_bytes(seed_field, BASE64_STANDARD.encode(encrypted).as_bytes())
            .unwrap();
        out.flush().unwrap();
        drop(out);
        body
    }

    fn current_login_token(uid: u64, retcode: u32, seed_field: u32, seed: u64) -> Vec<u8> {
        current_login_token_with_key(&key_5(), 5, uid, retcode, seed_field, seed)
    }

    fn legacy_7_2_layout(uid: u64) -> Vec<u8> {
        let encrypted = RsaPublicKey::from(&key_5())
            .encrypt(&mut OsRng, Pkcs1v15Encrypt, &123456789u64.to_be_bytes())
            .unwrap();
        let mut body = Vec::new();
        let mut out = CodedOutputStream::vec(&mut body);
        out.write_string(5, "900000002").unwrap();
        out.write_uint64(9, uid).unwrap();
        out.write_uint32(14, 0).unwrap();
        out.write_uint32(440, 5).unwrap();
        out.write_bytes(477, BASE64_STANDARD.encode(encrypted).as_bytes())
            .unwrap();
        out.flush().unwrap();
        drop(out);
        body
    }

    #[test]
    fn current_login_token_exports_game_uid_and_verified_seed() {
        let keys = [key_4(), key_5()];
        for (key, key_id) in [(&keys[0], 4), (&keys[1], 5)] {
            for uid in [100_000_000, 700_000_001, 800_000_001, u32::MAX] {
                let token =
                    current_login_token_with_key(key, key_id, u64::from(uid), 0, 253, 123456789);
                assert_eq!(token_login(&token, &keys), Some((uid, 123456789)));
            }
        }
    }

    #[test]
    fn identity_requires_success_and_a_reviewed_rsa_field() {
        let keys = [key_5()];
        for body in [
            current_login_token(800_000_001, 1, 253, 123456789),
            current_login_token(0, 0, 253, 123456789),
            current_login_token(99_999_999, 0, 253, 123456789),
            current_login_token(u64::from(u32::MAX) + 1, 0, 253, 123456789),
            current_login_token(800_000_001, 0, 942, 123456789),
            vec![0xff],
        ] {
            assert_eq!(token_login(&body, &keys), None);
        }
        let good = current_login_token(800_000_001, 0, 253, 123456789);
        assert_eq!(token_login(&good, &[]), None);
    }

    #[test]
    fn legacy_layout_is_not_accepted() {
        let keys = [key_5()];
        assert_eq!(token_login(&legacy_7_2_layout(800_000_001), &keys), None);
    }

    #[test]
    fn conflicting_or_mistyped_identity_is_not_silently_accepted() {
        let keys = [key_5()];
        let base_token = current_login_token(800_000_001, 0, 253, 123456789);
        for (field, wrong_type) in [
            (LOGIN_SCHEMA.uid_field, false),
            (LOGIN_SCHEMA.retcode_field, false),
            (LOGIN_SCHEMA.key_id_field, false),
            (LOGIN_SCHEMA.server_rand_key_field, true),
        ] {
            let mut body = base_token.clone();
            let mut out = CodedOutputStream::vec(&mut body);
            if wrong_type {
                out.write_uint32(field, 1).unwrap();
            } else {
                out.write_uint32(field, 800_000_002).unwrap();
            }
            out.flush().unwrap();
            drop(out);
            assert_eq!(token_login(&body, &keys), None);
        }
    }
}
