//! Minimal runnable custom `Store` and `ChunkResolver` wired together with `VirtualStore`.
//! Compiles even with `--no-default-features`.

use std::collections::HashMap;
use std::future::{self, Future};
use std::sync::Arc;

use zarr_virtual::{
    ByteRange, Bytes, ChunkLocation, ChunkResolver, EndpointPolicy, Error, ErrorKind, GetOptions,
    GetRange, GetResult, MaybeSend, Origin, ReadLimits, Store, Unresolved, VirtualStore,
};

struct MapStore(HashMap<String, Bytes>);

impl Store for MapStore {
    async fn get(&self, key: &str, opts: GetOptions<'_>) -> Result<Option<GetResult>, Error> {
        let Some(data) = self.0.get(key) else {
            return Ok(None);
        };
        let total = data.len() as u64;
        let slice = match opts.range {
            None => data.clone(),
            Some(GetRange::Bounded(r)) if r.end() > total => {
                return Err(
                    Error::new(ErrorKind::InvalidInput, "range out of bounds").with_key(key)
                );
            }
            Some(GetRange::Bounded(r)) => data.slice(r.offset() as usize..r.end() as usize),
            Some(GetRange::Suffix(n)) => data.slice((total - n.min(total)) as usize..),
        };
        if let Some(max) = opts.max_bytes
            && slice.len() as u64 > max
        {
            return Err(Error::new_limit("response bytes", slice.len() as u64, max).with_key(key));
        }
        Ok(Some(GetResult::new(slice).with_total_size(total)))
    }

    fn origin(&self) -> Origin {
        Origin::Local
    }
}

struct PackedResolver {
    key: Arc<str>,
}

impl ChunkResolver for PackedResolver {
    fn resolve<'a>(
        &'a self,
        key: &'a str,
    ) -> impl Future<Output = Result<Option<ChunkLocation>, Error>> + MaybeSend {
        let loc = match key {
            "a/0" => Some(ChunkLocation::Store {
                key: Arc::clone(&self.key),
                range: Some(ByteRange::from_offset_len(0, 4).unwrap_or_else(|_| unreachable!())),
            }),
            "a/1" => Some(ChunkLocation::Store {
                key: Arc::clone(&self.key),
                range: Some(ByteRange::from_offset_len(4, 4).unwrap_or_else(|_| unreachable!())),
            }),
            _ => None,
        };
        future::ready(Ok(loc))
    }
}

fn main() -> Result<(), Error> {
    futures_executor::block_on(async {
        let backing = MapStore(HashMap::from([
            ("packed.bin".into(), Bytes::from_static(b"AAAABBBB")),
            (
                "zarr.json".into(),
                Bytes::from_static(b"{\"zarr_format\":3,\"node_type\":\"group\"}"),
            ),
        ]));
        let store = VirtualStore::new(
            backing,
            PackedResolver {
                key: Arc::from("packed.bin"),
            },
            Unresolved::PassThrough,
            EndpointPolicy::default(),
            ReadLimits::default(),
        );

        let chunks = store.get_many(&["a/0", "a/1", "zarr.json"], 4).await?;
        assert_eq!(chunks[0].as_deref(), Some(&b"AAAA"[..]));
        assert_eq!(chunks[1].as_deref(), Some(&b"BBBB"[..]));
        assert!(chunks[2].is_some());
        println!("custom_store OK");
        Ok(())
    })
}
