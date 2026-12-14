//! Differential oracle verifying Icechunk v2 (`spec_version=2`) embedded `repo`
//! `virtual_chunk_containers` enforcement against official `icechunk 2.4.2` (`zarr 3.4.2`).
//!
//! In Icechunk v2, `Repository.save_config()` embeds the serialized `RepositoryConfig`
//! (including `virtual_chunk_containers`) as a FlexBuffers blob in slot 9 of the `repo`
//! FlatBuffer object instead of writing a separate `config.yaml` file.
//!
//! Reference versions: `icechunk==2.4.2`, `zarr==3.4.2` (seed `202612130952`).
//!
//! Reproduce fixtures with:
//! ```text
//! uv run --with icechunk==2.4.2 --with zarr==3.4.2 python3 -c '...'
//! ```

#![cfg(feature = "icechunk")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::HashMap;
use std::future::{self, Future};

use bytes::Bytes;
use futures_executor::block_on;
use zarr_virtual::{
    AuthorizedUri, ConfigYaml, EndpointPolicy, Error, ErrorKind, GetOptions, GetRange, GetResult,
    IcechunkRef, IcechunkStore, LocalTargets, MaybeSend, Origin, Store, UndeclaredContainers,
};

#[derive(Debug, Default, Clone)]
struct FakeStore {
    objects: HashMap<String, Bytes>,
    externals: HashMap<String, Bytes>,
}

impl FakeStore {
    fn from_fixture(
        repo_hex: &str,
        snap_id: &str,
        snap_hex: &str,
        man_id: &str,
        man_hex: &str,
    ) -> Self {
        let mut objects = HashMap::new();
        objects.insert("repo".into(), Bytes::from(decode_hex(repo_hex)));
        objects.insert(
            format!("snapshots/{snap_id}"),
            Bytes::from(decode_hex(snap_hex)),
        );
        objects.insert(
            format!("manifests/{man_id}"),
            Bytes::from(decode_hex(man_hex)),
        );
        let mut externals = HashMap::new();
        externals.insert(
            "https://data.example.com/v1/a.bin".into(),
            Bytes::from_static(b"DATA"),
        );
        externals.insert(
            "https://evil.example.com/v2/b.bin".into(),
            Bytes::from_static(b"EVIL"),
        );
        externals.insert(
            "s3://bucket-a/prefix/b.bin".into(),
            Bytes::from_static(b"S3OK"),
        );
        externals.insert(
            "file:///mnt/virtual/c.bin".into(),
            Bytes::from_static(b"FILE"),
        );
        Self { objects, externals }
    }
}

fn slice_bytes(b: &Bytes, range: Option<GetRange>) -> Bytes {
    match range {
        Some(GetRange::Bounded(r)) => b.slice(r.offset() as usize..r.end() as usize),
        Some(GetRange::Suffix(n)) => b.slice(b.len().saturating_sub(n as usize)..),
        None => b.clone(),
    }
}

impl Store for FakeStore {
    fn origin(&self) -> Origin {
        Origin::Local
    }

    fn get<'a>(
        &'a self,
        key: &'a str,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        let res = self
            .objects
            .get(key)
            .map(|b| GetResult::new(slice_bytes(b, opts.range)));
        future::ready(Ok(res))
    }

    fn get_external<'a>(
        &'a self,
        uri: &'a AuthorizedUri,
        opts: GetOptions<'a>,
    ) -> impl Future<Output = Result<Option<GetResult>, Error>> + MaybeSend {
        let res = self
            .externals
            .get(uri.as_str())
            .map(|b| GetResult::new(slice_bytes(b, opts.range)));
        future::ready(Ok(res))
    }
}

fn decode_hex(s: &str) -> Vec<u8> {
    assert!(s.len().is_multiple_of(2));
    s.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| {
            let hi = (c[0] as char).to_digit(16).unwrap();
            let lo = (c[1] as char).to_digit(16).unwrap();
            ((hi << 4) | lo) as u8
        })
        .collect()
}

fn permissive_policy() -> EndpointPolicy {
    EndpointPolicy::allow_prefixes([
        "https://data.example.com/",
        "https://evil.example.com/",
        "s3://bucket-a/",
    ])
    .unwrap()
    .local_targets(LocalTargets::AnyPath)
}

#[test]
fn official_icechunk_v2_single_vcc_enforces_declared_container_across_all_ref_kinds() {
    block_on(async {
        let backing = FakeStore::from_fixture(
            SINGLE_VCC_REPO_HEX,
            SINGLE_VCC_SNAP_ID,
            SINGLE_VCC_SNAP_HEX,
            SINGLE_VCC_MAN_ID,
            SINGLE_VCC_MAN_HEX,
        );
        let refs = [
            IcechunkRef::main(),
            IcechunkRef::tag("v1").unwrap(),
            IcechunkRef::snapshot(SINGLE_VCC_SNAP_ID).unwrap(),
        ];

        for version in refs {
            // Default UndeclaredContainers::Deny MUST allow virtual chunks inside the
            // container declared in v2 `repo` slot 9, and refuse chunks outside it.
            let store = IcechunkStore::builder(backing.clone())
                .version(version.clone())
                .endpoints(permissive_policy())
                .open()
                .await
                .unwrap();

            let ok = store
                .get("v/c/0", GetOptions::default())
                .await
                .unwrap()
                .expect("allowed virtual chunk");
            assert_eq!(&ok.bytes[..], b"DATA");

            let denied = store
                .get("v/c/1", GetOptions::default())
                .await
                .expect_err("out-of-container virtual chunk must be refused");
            assert_eq!(denied.kind(), ErrorKind::Forbidden);

            // Even with EndpointPolicyOnly, an explicit v2 repo allowlist must still be enforced.
            let store_opt = IcechunkStore::builder(backing.clone())
                .version(version)
                .undeclared_containers(UndeclaredContainers::EndpointPolicyOnly)
                .endpoints(permissive_policy())
                .open()
                .await
                .unwrap();
            assert_eq!(
                &store_opt
                    .get("v/c/0", GetOptions::default())
                    .await
                    .unwrap()
                    .unwrap()
                    .bytes[..],
                b"DATA"
            );
            let denied_opt = store_opt
                .get("v/c/1", GetOptions::default())
                .await
                .expect_err("declared v2 container allowlist must not be bypassed");
            assert_eq!(denied_opt.kind(), ErrorKind::Forbidden);
        }
    });
}

#[test]
fn official_icechunk_v2_multi_vcc_reads_https_s3_and_file_containers() {
    block_on(async {
        let backing = FakeStore::from_fixture(
            MULTI_VCC_REPO_HEX,
            MULTI_VCC_SNAP_ID,
            MULTI_VCC_SNAP_HEX,
            MULTI_VCC_MAN_ID,
            MULTI_VCC_MAN_HEX,
        );
        for version in [
            IcechunkRef::main(),
            IcechunkRef::tag("v1").unwrap(),
            IcechunkRef::snapshot(MULTI_VCC_SNAP_ID).unwrap(),
        ] {
            let store = IcechunkStore::builder(backing.clone())
                .version(version)
                .endpoints(permissive_policy())
                .open()
                .await
                .unwrap();
            assert_eq!(
                &store
                    .get("v/c/0", GetOptions::default())
                    .await
                    .unwrap()
                    .unwrap()
                    .bytes[..],
                b"DATA"
            );
            assert_eq!(
                &store
                    .get("v/c/1", GetOptions::default())
                    .await
                    .unwrap()
                    .unwrap()
                    .bytes[..],
                b"S3OK"
            );
            assert_eq!(
                &store
                    .get("v/c/2", GetOptions::default())
                    .await
                    .unwrap()
                    .unwrap()
                    .bytes[..],
                b"FILE"
            );
        }
    });
}

#[test]
fn official_icechunk_v2_null_vcc_and_unsaved_config_match_v1_semantics() {
    block_on(async {
        // Saved default config (`virtual_chunk_containers: null` in v2 `repo` slot 9)
        // explicitly declares an empty allowlist: denied even under EndpointPolicyOnly.
        let null_backing = FakeStore::from_fixture(
            NULL_VCC_REPO_HEX,
            NULL_VCC_SNAP_ID,
            NULL_VCC_SNAP_HEX,
            NULL_VCC_MAN_ID,
            NULL_VCC_MAN_HEX,
        );
        for undeclared in [
            UndeclaredContainers::Deny,
            UndeclaredContainers::EndpointPolicyOnly,
        ] {
            let store = IcechunkStore::builder(null_backing.clone())
                .undeclared_containers(undeclared)
                .endpoints(permissive_policy())
                .open()
                .await
                .unwrap();
            let err = store
                .get("v/c/0", GetOptions::default())
                .await
                .expect_err("explicit null virtual_chunk_containers must deny");
            assert_eq!(err.kind(), ErrorKind::Forbidden);
        }

        // Unsaved config (slot 9 absent in v2 `repo`): Undeclared -> denied by default,
        // allowed when caller opts in with EndpointPolicyOnly.
        let unsaved_backing = FakeStore::from_fixture(
            UNSAVED_REPO_HEX,
            UNSAVED_SNAP_ID,
            UNSAVED_SNAP_HEX,
            UNSAVED_MAN_ID,
            UNSAVED_MAN_HEX,
        );
        let denied = IcechunkStore::builder(unsaved_backing.clone())
            .endpoints(permissive_policy())
            .open()
            .await
            .unwrap()
            .get("v/c/0", GetOptions::default())
            .await
            .expect_err("unsaved v2 config must be denied by default");
        assert_eq!(denied.kind(), ErrorKind::Forbidden);

        let allowed = IcechunkStore::builder(unsaved_backing)
            .undeclared_containers(UndeclaredContainers::EndpointPolicyOnly)
            .endpoints(permissive_policy())
            .open()
            .await
            .unwrap()
            .get("v/c/0", GetOptions::default())
            .await
            .unwrap()
            .expect("unsaved v2 config allowed under EndpointPolicyOnly");
        assert_eq!(&allowed.bytes[..], b"DATA");
    });
}

#[test]
fn explicit_config_yaml_override_takes_precedence_over_v2_repo_config() {
    block_on(async {
        let backing = FakeStore::from_fixture(
            SINGLE_VCC_REPO_HEX,
            SINGLE_VCC_SNAP_ID,
            SINGLE_VCC_SNAP_HEX,
            SINGLE_VCC_MAN_ID,
            SINGLE_VCC_MAN_HEX,
        );

        // ConfigYaml::Absent suppresses v2 repo config lookup.
        let absent_store = IcechunkStore::builder(backing.clone())
            .config_yaml(ConfigYaml::Absent)
            .endpoints(permissive_policy())
            .open()
            .await
            .unwrap();
        let err = absent_store
            .get("v/c/0", GetOptions::default())
            .await
            .expect_err("ConfigYaml::Absent must treat containers as undeclared");
        assert_eq!(err.kind(), ErrorKind::Forbidden);

        // ConfigYaml::Bytes overrides the v2 repo config with caller-supplied YAML.
        let yaml = b"virtual_chunk_containers:\n  - url_prefix: https://evil.example.com/v2/\n";
        let bytes_store = IcechunkStore::builder(backing)
            .config_yaml(ConfigYaml::Bytes(yaml))
            .endpoints(permissive_policy())
            .open()
            .await
            .unwrap();
        assert_eq!(
            bytes_store
                .get("v/c/0", GetOptions::default())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Forbidden
        );
        assert_eq!(
            &bytes_store
                .get("v/c/1", GetOptions::default())
                .await
                .unwrap()
                .unwrap()
                .bytes[..],
            b"EVIL"
        );
    });
}

#[test]
fn v2_repo_slot_9_overrides_retained_legacy_v1_config_yaml() {
    block_on(async {
        let mut backing = FakeStore::from_fixture(
            SINGLE_VCC_REPO_HEX,
            SINGLE_VCC_SNAP_ID,
            SINGLE_VCC_SNAP_HEX,
            SINGLE_VCC_MAN_ID,
            SINGLE_VCC_MAN_HEX,
        );
        // Retained legacy v1 config.yaml allows evil.example.com and omits data.example.com.
        backing.objects.insert(
            "config.yaml".into(),
            Bytes::from_static(
                b"virtual_chunk_containers:\n  - url_prefix: https://evil.example.com/v2/\n",
            ),
        );

        for version in [
            IcechunkRef::main(),
            IcechunkRef::tag("v1").unwrap(),
            IcechunkRef::snapshot(SINGLE_VCC_SNAP_ID).unwrap(),
        ] {
            let store = IcechunkStore::builder(backing.clone())
                .version(version)
                .endpoints(permissive_policy())
                .open()
                .await
                .unwrap();

            // Authoritative v2 repo slot 9 allows data.example.com (`v/c/0`) and denies
            // evil.example.com (`v/c/1`), ignoring the retained legacy v1 config.yaml.
            assert_eq!(
                &store
                    .get("v/c/0", GetOptions::default())
                    .await
                    .unwrap()
                    .unwrap()
                    .bytes[..],
                b"DATA"
            );
            let denied = store
                .get("v/c/1", GetOptions::default())
                .await
                .expect_err("stale v1 config.yaml must not override v2 repo slot 9");
            assert_eq!(denied.kind(), ErrorKind::Forbidden);
        }
    });
}

// Official `icechunk 2.4.2` (`zarr 3.4.2`) `spec_version=2` fixtures:
const UNSAVED_SNAP_ID: &str = "0XYSK4PYJX7QF4CXDJ2G";
const UNSAVED_MAN_ID: &str = "9T5HCF9RGT24R4KF99TG";
const UNSAVED_REPO_HEX: &str = "494345f09fa78a4348554e4b69632d322e342e322020202020202020202020202020202002060128b52ffd609001550d00d6954c4230893a6b902a4ee0b2f5094c7aa5246133ea977481621fe06e7eb52536bfe9b0cf82818e236e552bd43d2d4e871f9104968dc29c001408a86b1096812350691099022e0044003f00a506acfffb4bf5bff72e18fd2ffc0d3ff715f355f3d5fc4dfc6df39b691b3c733866f06fefeecae2a00b6d61fc618377a80a90c83c9920b3234a95171e0ed24445a03059dedbfb0bf7b8c792544a952329436592404e2a8b8fc8e383e33143e387243da0d0588e24278d9db25f33256480181bbfc4e8dfdc7befe71c59c020a06632e14108f15fc2bfb9355f9e41c71d927fbb378303090a1cdeb2076e7998658d1078252850a27180820104012adddd5c737753fe5618c2c48ff93ff18b0b56435b67cbae565fc50dadb5d6873a2d4d65ab99fd233e535fe404605f2c4bb3309b3991a5343b4b63672f20300222308aad0f438441872cafdcf1c4061f32b88c583800da3146fc13c000836703b8c0818d3d3858a2db46c226d73cf847d08acd0d2db43f187b4b9c2be78c2d0c2c6fdb22c2066f7dc5b6bc17d9467cb00d8c8d007d9eaff4b43b4f08776ddcccdcf4476dcecbf5e4954b5bf1e1215e370f";
const UNSAVED_SNAP_HEX: &str = "494345f09fa78a4348554e4b69632d322e342e322020202020202020202020202020202002010128b52ffd607002bd0f005659573f306d9bc65807f2d0841d7b88985960c292308e86929a8bea0de156a8b7057f37beb591df6e766fbaa83ca5987a4def2ba5d16873e1e3c435641be0b6da96024500480048000f853c24f24b2fb1542350800801492002fa47465680fc9b5f72804c850c05220400442f51f1ef85cd8386090f3898d8d0e163f157ef9431aece98faa337ae389b6bc14f0911cba486cd4b46cb13399fdde9839153ab907699a691f37abb146e5d16e9e380f2edeee5611acd2c8eec36d7b354a975cf532d5821a681d99d0aecee4e11f6f262076eb8b73b79044f9e2c514ffe336168e424a4d58a19a4b3721e48298cd89406f6f22ae4a05363510a2978eca5cb68b45688e162f564b82b62f37a1bdd063bac6dd334af42678514762257b70e6a02ff7f8869eaea68cad3d455935a257a9d6ed26c043f849770a2c4f621c3470a1292bf18638b2bca171d95a863300534b0f06139300083838fae96a068696a097a8d0341a8212542c49954936861f60c4002444aa1751260152eabb4aab4f67feb19c300ae1aa8dc09e397cf418b60557fff9d1aa8654cc105b5d759d1785ec9be0d6c0078945b6432fdfb7bbf2b9586443bfb27028d2f6370e95207b0d3aa827d4a66f5fdf98b15fcb95dc912f6c3670a3f2d48db98cffb0f4694be938337698137f78bc75988ea996fe3a2e05ea30f9a3774886520b455a50a";
const UNSAVED_MAN_HEX: &str = "494345f09fa78a4348554e4b69632d322e342e322020202020202020202020202020202002020128b52ffd20a825040002471a27902b8d01ffab83e8ae66260274d3be512420380731015b37dc47e451b6b2fe93dd64d42c0c4901ff924703ae162a5a59129c2257b596096e5c87aa6172c548fd848f9e9dbff47c349c0da2f3b7ddec777be867148515585c30d1419061ec06fc797bb0835052e2cf0900bf42fe9d037c95272a02705a041b0c45eccf1b0c400c";

const NULL_VCC_SNAP_ID: &str = "2MAVWPAXXQTAK9AA42BG";
const NULL_VCC_MAN_ID: &str = "0CJ9AA8GTZHADRJ4Q180";
const NULL_VCC_REPO_HEX: &str = "494345f09fa78a4348554e4b69632d322e342e322020202020202020202020202020202002060128b52ffd60a804751a00b66f9b430093d41afcdd13a0fd81ae0045d10250aa142d280080de697d336ee95622f76b15a24adb24f713ee0e0c1c0fa95465a3a591809b20775b1fb884f80b72112b48da96297f0082009600d3044d8d5d6dc59bec5923bb7aed351c756532db4e56cd26cb5e3b3d14b38b3785dce62ab57676afad66df64dcec3a2fe36a16edf434691335496f275ff1ce9aedbc373491a555979d9debc6139ce7cae2e4a8c6d1c76cfc9dc76e7cc7c177267cc7e53da6f7a0de33833dbaf49b4c7ab4e8d0a03f0398c1a313ae8cc36f125c37392aaf773b6a432984b004e102f80f88e02f195bf48b711ce31cbbe0371806c69cba6496acdacb8bf46adeb6791be5e866e3d64a2d8bf24a96bc739b5d36af64bdbca849aed24b59d37a71b6a4e5bcedf5eadce8fd7c3ef03990f3808002ce165bad7a22933494a39376777624247b428f0de78c2101f654416dd4e464d16f161e4a061d22754c16562b27548aa5e5e525e6848261250246c4cb09eac46344c5a9f17d9f8d0d1748b8a8c8c8a85e3a9c501a4eab0b30ab189713136ac5a492920221c28ae9644a3979068fd0b428a97694f8437f06f87fdf37f388ffc6c309b0347ac14f6310367a053660d5309b300a58e910180b4c621530cea06b8ba3b19baf68378f8bf535bba7465bd17a95dacceef5b5b345038f62f363a03fdff70199198df161097341082109fcd6da454bff02dff7c978d6544135494d6eba7aa9adafb9fa0f84087ddff7a94c094288b0f052f4d0410a403ae4832460d1a147a505fc3f4362149b1fbbf3e791202e7e91e7071db8e4392a3718262c336814195242068701039f3f7716fd7969319d52302d32232c6c488180f0812525f5e1e474faa10a5fa8312143ca20129a40d228519a31500221a4ca78031190ad738ca6a4a96c6c074b80c160d9d73865743aff3503f4e46af4cc85e87cc28c32e70e715a24382fb671ba589267021cbbe1f1c4eb1a9b75f3743a6ac190feb7ac67785ba611ccfe5a49455d889a73aca0fdef2df0f2038a67d1fa0dcdac48e3db5e2bf313c4ed0974bd982615a4f2476edfd65cb69bbb76cf69dacb93d60ec76e33f196c51d883f616c978f364630c33e98180a96ef28963e95687c66018f298014207ca4202807c08525c88000d6575d371e17d3b35e47a6ac69c69bf72bbac30f5521970a";
const NULL_VCC_SNAP_HEX: &str = "494345f09fa78a4348554e4b69632d322e342e322020202020202020202020202020202002010128b52ffd607002a50f005699563e306d9bc65bf5217250b907b30e306b9ea1746eddd150e450a83fd2b6f069b1b5b5f6dbcdeee13b47d97ed1627243293d927f7779600110643bf874d89602440048004800ff60f8a7c31fbd6463c0060e83e384008ee71f193161e1d7fc9201601e541080a828a09794f837c22a98508184886a01070b8b9f7aa77c3175e5e987d698da68ae043f2511cba6c4b66b46ab133721bb524835375921ed329999dbf57629d4ba2cd2e701e7dbddcbc324cdaccdec34d7dba85376af532d58219651ed4a04767725067b79910335dcdb9540024f9e1c4d4f3e44aa68e426a4d58a19a45be53a905218b16d16d8cbabd0836e198b52e800642f1d46d25a61c5c5dac17057c4b6eb69741afcb0344d669e856e1552c8895cd53a9809ffff05e9696a68cad2d3554e69811ea7db68b681bfe31b48902332ea83861092aff8e20053942b3e2c504786032214443c4c18102a140f4d1d3dd0d1d3d1f3190741a8212542c49954936861f60c4002444aa1751260152eabb4aab4f67feb19c300ae1aa8dc09e397cf418b60557fff9d1aa8654cc105b5d759d1785ec9be0d6c0078945b6432fdfb7bbf2b9586443bfb27028d2f6370e95207b0d3aa827d4a66f5fdf98b15fcb95dc912f6c3670a3f2d48db98cffb0f4694be938337698137f78bc75988ea996fe3a2e05ea30f9a3774886520b455a50a";
const NULL_VCC_MAN_HEX: &str = "494345f09fa78a4348554e4b69632d322e342e322020202020202020202020202020202002020128b52ffd20a825040002471a27a0298d01ffa0e01f7ac5b50058ff2ce6375ace264fac89d7e966372caa469e3acbe5a28ada4252ff924723ae1e282a4d9e084526692b50dcb90ed50435cd19fd8447fcfaed0c190aca8d40feecf6dacddef91703a3a82e95c6414b01703bf0bfd9831b247a16ff0b0900bf42fe9d037c95272a02705a041b0c45eccf1b0c400c";

const SINGLE_VCC_SNAP_ID: &str = "7E16FA4A8JFFX7A14CVG";
const SINGLE_VCC_MAN_ID: &str = "95T7QK3QK04WAK4EKPRG";
const SINGLE_VCC_REPO_HEX: &str = "494345f09fa78a4348554e4b69632d322e342e322020202020202020202020202020202002060128b52ffd603005d51c00c674ab45f094d41ad880992c4de1018ee6b01d17af229a15ab586426e4b08dc0ec962e237befa884a8d2363bc14b1de0d225da01373212ec8b373842e6b013d28feb6b1a4c6d76cb148d009300a50009b2694eb5b3db68ab7e396a82069c21e89a38dcb4660bc16baff9ea8bdbb82d6d811c6dd96ba9788286f3de6cde1f58ada521cc03b971b88f86a1c87d20372d15bb2d36bbadde7083cd4b6bb6f4e2d0cc5607be2c0d5f77da7ce28b9bf4abdd57bfa3fa3ddfa1f09e1aefd1f19e1effb9f11f1cff09925d5afb4d365d9af468d1a003dce0d2bfcd8bcbf06b01b0d985e2d4dbbe51283194077227dac1bced869e50a8081676ef6b1bd2af6e57bc618dd52aa5d4a43c91039107fed0d9a45b9ce318eff825dfc13272e69643b736b08389b3de4ef43cd1ab5ff5ecdcdaade3e676b7d676a947438edead051367b77d60bdb545ad38a96bb39fb8bd2248bd7a412090fc8eeca00828e878d3e5026db88da67e95d6f0d2b0a4e4cfe8b3e59d2d041a3ca4585220a4c4c4b4a4583327159117980e8d711c6ba4468840999161a5562f2b164ccbea038acb8a755a615949a9a854290f56522c29d5e91b00a051a1c10c61f08ffe97711c49ccfa71bc9c204f34ed44ca574807a2b34b17c958bc3ac4a8cc46f662990c49e623bb91a15804babe3a430a9bd613bf09c26838edaa6b5a11ac311ac2be96baeab7799a0029252849da13422ea50b1ded23a50cc9e54f4ddf54170d038f12fb33d1a0711c8350aecef952cb5e25f20b82e1b4f52f60328ea38c16cda9dd564d7042f0560bc268cc6f00c1681cc75185461052248578f383874980e9519194df3460d2a34bda03fe27b1e0418f12fbb33d83067024e7277d7e918143ffd5cd635150014692182f2e66d4ac90001ab467d2a0554a05c42ac5034bc5058388990fab10205e66369c54464a7008891e9916bd67b5ead0a202732162a8019972482124338104429424d5185002215366e701115031646e480a9a4a8d8d35cb8741d35c6c90a90046f17f34104f9e86573c04825ab6ed579fe7691397c6b6d8763aecb253e51cf2f1f11ac856590ccc03a00b8efddb457b0cb6652d47324595779d6a6cb102eaa0b103fc7c7cf0c10f1358f5cc659c956648587cf3015d5d790a4c5a52462363d3acaaa77cfd94822b8b9db8a1ebedd7f32f56419e8ae703c9539a82f9f1a2e2fd7e93dde4f7c67430bc0c135458b30ea4f4f988fd6766742ceda3404adacff00d00a321d105e6588f3b643cb6fd39d4416e1689c3f73e5753097f2acfe00f";
const SINGLE_VCC_SNAP_HEX: &str = "494345f09fa78a4348554e4b69632d322e342e322020202020202020202020202020202002010128b52ffd607002c50f007659573f206f9bc60787084c00c004b00c60046ca415d844008a0d23cd773d44db86bf1b5fdbc86f37bbb781f10daa0eb06fd891a93630da78460ea59bb741a5cfda144500480048002f09f112915ffa09c78613538748e20305c93f32c2c2c3cff92707d054c06880620340f49315ff2628a020a4850606173864163afeeaddf2c5d518537fb4c655877379fc9652c3e625a3f5899dd0ee14caec1e9053ab907699b691f37abb146e5d16e9fb80f2ed2ee6611acdac8eec38d7e3a852ebdea75ab0422c23b33b6decee4e1016f3a20772b8b73b810294256aca87a60c8d9c84b45a31837456ee032985119b12c1625e851f746e2c4ae104d0623a8d466b85192ed68f86bb2236afa7d16d10c4da366df32e745648a1277275ebe0266259ff7f8969eaea68cbd3d45593da257a9e6ed2ec05ff838f40408501111dd3448ac957be58c095e50ac825021182c1c1880119248880aac747574bd1d2d492e4339e7241a8212152c49954936861f60c400245aacc781260352ea9b4aab4f67feb19c7015c35b0ec5467919db54f429bf3869b1a4c654c80ebd74433a3d1d8994e49bf9787bfe921b33eb621e3de2bb386e4ddcf89f5c7010c6fde14c799b452c13f93ffee888ba5109ecf3ea2a4e4f3667a755a405b643ffb59182dfbf6f072b64e52bdc501be227b46b641a2385ea7b79ad774e8a51fdaa35205";
const SINGLE_VCC_MAN_HEX: &str = "494345f09fa78a4348554e4b69632d322e342e322020202020202020202020202020202002020128b52ffd60080015050052881d28902b8d01ff376dd34f020ff79e037fa286fc8808426c4bdacb34457b6cb5b2de809bf13bb3ff9602ff730db34e06021a3a2a494a7bc8f67a4c925ad83525545a5546771310ac56ea2facf8761c3ef607301f4286763494dffd6ec3dd03feb6b954169c8125e299d4e8b7e08776c7df7f839aa23f061100c01820d31538c0c2d0dabbc5ccc018e81fdce33080bc3bdb54f500884ec2194359bb545b62600c";

const MULTI_VCC_SNAP_ID: &str = "AMV66Y4Q82XPMTCQERB0";
const MULTI_VCC_MAN_ID: &str = "YRYB4JSP8HTGYA50JNR0";
const MULTI_VCC_REPO_HEX: &str = "494345f09fa78a4348554e4b69632d322e342e322020202020202020202020202020202002060128b52ffd609006ad2300da43780d48d0546d3a9091c029b7000321d1054e141a57e0924fb1185037452bcbc78d65db7e692f1524236df2e66e2909c4010980a3935bc7f318f4af5a65f878be3ca531131fd5ebf55bdb29b600bc00c400b3571483e271166d7f358b4422f96312db0420c0beb95a591f8ef254b076bdb9af89c94948ff7579ec100c5cef13154f8fb6aa3e734d82c7ce6b57b3c5bd7be8b519bf07ac1d47b9e35659ae5538e3164bf49df9877e076dc5b86ff859ee2d0eec7b450eb4dcc42d7a94353d5af3a5e1ccdd73dcb9c533559eed70df2e4f1f50ecb8d960f5c0fa835efc07fda0197f88f48756fe10cc5f92fd25a6bfc4c1f5d2b5ff2b37bdf4eca48f2e7ac913bcf4ff3e1d47e1bf163ed79ac80dbebd56c6b3cb349ccd5dbb7a9873374d58cfa3c7a2fd5aa005e9bd2bce0c561baac03eaa2563da2d5834e9e9fb173ce0db465b72fb7022cfb6d1bce04c7b85930cdb0e96a548290fc88ffe75c62d3ca74739ebbdb3ffd455df707a577c7f14fcb665f0dbb68da6bdba3abe0d569ac57c2bab5629a526258b3c1059e0ffc9af675ff11c97f11defe4afe03bb2c3677e7215b55e28ce9a3df1fbc4af82f5c3f318538f9b345315cdfdf5e53a5355284e8f82b6e6aa6a2c061a4e9194ffa4ff11c67114710fff71fcb246b2682c2c529ec5c562f4eba50b0326e438dff9099482193907d00e280694613f3eba5d8175de0e27fe4470dab0efdbabab89455b597dc367dcab0ad24fd3b48b2720451cfbf590bc702a751c7ba69d060586cc32c6318d444a79222fff9bbea158db673997f6c28ffeb4cbb6d1e04c7b8f00c7ae906c204bb2e6d8b501524a1ab2cb44dddf757751239222052d2674f851a92344ffba5cafedf1e8fc44ecc375c71db768386f1fab40cb359ef3a37d339e013f8af5ff1a5d348e6390e6ea9cbfd4aece443e5b7b274e19c77186aa4fd495d6b5b9621bb686ff2a24e3388e304d2384480af1c7070f1380d2b39b4efa87fc37a13c3be925ed28ff7f1147b1fe5f075df41048c5ff8ce4ff48e5273f58e9a7c2825149dc7000e3874b71f84fbae8a06717cdcca43ce8c0dcc83cb8916093a3610606e765830b8314852b848593d14926d004d4050839203ec4e8a44e39313b156c369c6e522e33a9232870b01ae338da3865405d489d646c1e6cb0d139dd3058903a75b87141c9a44e302f2f0b62522799d38bcb9f20c4a32272a8f11862cc2064680289664692a8034002429032330f113035646c4624684a0a52a8d1014b87c1a35c2b98534a27f5ef72d8990c049b2c21a85a3add22cfaddf9ca7043cb294b77417e3b4cec6243e3fa68847565b7125e44c7c706141457fb0488f045bef113253b5be0afa16d4f8c3be757cd7c0641fda305970e8daeab325e2759f2c37805a6deba25f1de51359529433d21981715d7a25e57d12efcdab9ca10d4bd6cd6384097b68a9c06d95fa0981e120f8fb00ca874b37f3d0254dde109045492cd3e2a3f404cc56a0e1c8991d199bee3cf465ef3ce3b1e8801ec3047fd84387c7e84745894fc4b85bed574035a2f74100001f2c49004158efcaad3cc8ccb39343e72c508cef126d900ebf564eae1f";
const MULTI_VCC_SNAP_HEX: &str = "494345f09fa78a4348554e4b69632d322e342e322020202020202020202020202020202002010128b52ffd607002ad0f006699563e406b9bc6402c4ac849b96c38dc805916ae0b10c60a90bd62876cefeddf6bfdbcd67ebb596db710f2d198f420e8922983c9a3adc201b6f5e235292e99fd294300470048001fd1f0910ebff4128dce876a828711d440e40f0901b9f06f7ec9121909151b8398442ff9f857c0c7433ed880c003c295c1f153ef9629a6aeb8f2475f4c7136d7c66f095362db35a3058a9cd0ee14c2ec16989bac907699d4cced7abb146a5d16e9ebc0f976b77a98a499c599dde67a1a75caee81aa052bc42c30bb13c6eeeed460ab173d70c3bddda92394a5ca940f4d181ab90969b56206e9563910a414466c9b185bbd0a3b74d35894c2081d5b7519496b85182e565086bb22b65defa2d3e0c7d234a97917ba5548a1277255eba0266259ffffc77465ea68cbd3554e79899ea7db6876829fc13be0e0009221c4c5c200c94f4c318029cb139f4be4a1508140804e41c6020c07447c34b5348996ae2c45dee2290741a8212152c4995413b485d933400245aace3a122035366bb4aab4f67feb194b00e00a7bc7708a8137cff993d4c679079c1aa8654ce1d56008b34bc37225df7b147d79989b7148667dfc3d23958684bb3727c28f4f30f879c90e326951417f26ed8d92110b1ddec66e4409e783cc34e6b4435b250ffb291c59e27dd8e56c9db27a88637c45f54cb60151586fd737cd5b3ae2420f6d15af02";
const MULTI_VCC_MAN_HEX: &str = "494345f09fa78a4348554e4b69632d322e342e322020202020202020202020202020202002020128b52ffd6040005d0600524b272d802b4c63fda440cc00b2c00c628c8b484568dbd6f6b6d9871bf70361a000da5f4fbb524852341c9ccfd18f2d05ff6f13b29d15f089149d4f8bcfab8f62d75db456e937706810683519458bee43a8718218b4eb16aebfe01d804a420f5cea61d592d9d66aeeae8b948c7e02e667d8b66de39ff833fe80d9e12c383e2c855f7939995979e44fe805c6c10006d120a1f1e0f1b2c0dfacecbc4c128cf89b12003919f340e06ab20393011108402a863105ed3c3c038e6d15a23564cf1100f2ccb46428637fb6000362";
