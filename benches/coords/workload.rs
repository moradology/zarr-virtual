use std::hint::black_box;

use futures_executor::block_on;
use serde_json::json;
use stats_alloc::{INSTRUMENTED_SYSTEM, Region, StatsAlloc};
use zarr_virtual::{ChunkResolver, KerchunkStore, MemoryStore};

#[global_allocator]
static GLOBAL: &StatsAlloc<std::alloc::System> = &INSTRUMENTED_SYSTEM;

pub(crate) const COUNT: usize = 1024;

// Both harnesses resolve the same 32x32 viewport, reusing output capacity.
// Parsing, index construction and a parity check happen outside the measurements.
pub(crate) fn compare(mut measure: impl FnMut(&str, &mut dyn FnMut())) {
    let mut refs = json!({
        ".zgroup":{"zarr_format":2},
        "a/.zarray":{"zarr_format":2,"shape":[32,32],"chunks":[1,1],"dtype":"|u1",
            "compressor":null,"filters":null,"order":"C","fill_value":0}
    });
    let coords: Vec<_> = (0..COUNT as u64).map(|i| [i / 32, i % 32]).collect();
    for (i, [y, x]) in coords.iter().enumerate() {
        refs[format!("a/{y}.{x}")] = json!(["s3://bucket/data", i, 1]);
    }
    let manifest = serde_json::to_vec(&json!({"version":1,"refs":refs})).unwrap();
    let store = KerchunkStore::builder(MemoryStore::new())
        .parse(&manifest)
        .unwrap();
    let hierarchy = block_on(store.open_hierarchy()).unwrap();
    let array = hierarchy.array_ref("a").unwrap();
    let index = store.coordinate_index(array).unwrap();
    let mut single = Vec::with_capacity(COUNT);
    let mut batch = Vec::with_capacity(COUNT);
    let mut string_keys = || {
        single.clear();
        block_on(async {
            for pos in black_box(&coords) {
                let key = array.chunk_key(&pos.map(|v| v as usize)).unwrap();
                single.push(store.resolve(&key).await.unwrap());
            }
        });
        black_box(&single);
    };
    let mut numeric = || {
        index
            .resolve_coords_batch(black_box(&coords), &mut batch)
            .unwrap();
        black_box(&batch);
    };
    for (name, f) in [
        ("chunk_key + resolve", &mut string_keys as &mut dyn FnMut()),
        ("resolve_coords_batch", &mut numeric),
    ] {
        f();
        let region = Region::new(GLOBAL);
        f();
        let stats = region.change();
        println!(
            "{name}: {} allocations, {} reallocations, {} bytes per {COUNT} chunks",
            stats.allocations, stats.reallocations, stats.bytes_allocated
        );
        measure(name, f);
    }
    assert_eq!(single, batch);
}
