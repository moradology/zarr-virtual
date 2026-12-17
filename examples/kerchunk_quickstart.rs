//! Minimal runnable Kerchunk v1 quickstart using `MemoryStore`.

use zarr_virtual::{EndpointPolicy, GetOptions, KerchunkStore, LocalTargets, MemoryStore, Store};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    futures_executor::block_on(async {
        let mut backing = MemoryStore::new();
        backing.insert("data/granule.bin", vec![1u8, 2, 3, 4, 5, 6, 7, 8]);

        let manifest = serde_json::json!({
            "version": 1,
            "templates": { "d": "data" },
            "refs": {
                ".zgroup": {"zarr_format": 2},
                "temp/.zarray": {
                    "zarr_format": 2, "shape": [2, 2], "chunks": [1, 2],
                    "dtype": "|u1", "compressor": null, "fill_value": 0
                },
                "temp/0.0": ["{{d}}/granule.bin", 0, 2],
                "temp/1.0": "base64:CQo="
            }
        });

        let store = KerchunkStore::builder(backing)
            .manifest_uri("manifest.json")
            .endpoints(EndpointPolicy::default().local_targets(LocalTargets::AnyPath))
            .parse(&serde_json::to_vec(&manifest)?)?;

        let hierarchy = store.open_hierarchy().await?;
        let temp = hierarchy.array("temp").ok_or("missing temp array")?;
        println!(
            "array temp: shape={:?}, chunks={:?}",
            temp.shape, temp.chunk_shape
        );

        let batch = store
            .get_many(&["temp/0.0", "temp/1.0", "temp/9.9"], 4)
            .await?;
        assert_eq!(batch[0].as_deref(), Some(&[1, 2][..]));
        assert_eq!(batch[1].as_deref(), Some(&[9, 10][..]));
        assert_eq!(batch[2], None);

        let single = store
            .get("temp/0.0", GetOptions::default().with_bounded_range(1, 1)?)
            .await?
            .ok_or("missing temp/0.0")?;
        assert_eq!(&single.bytes[..], &[2]);
        println!("kerchunk_quickstart OK");
        Ok(())
    })
}
