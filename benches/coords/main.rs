//! Run with `cargo bench --bench coords`.
mod workload;

fn main() {
    workload::compare(|name, run| {
        let start = std::time::Instant::now();
        let mut chunks = 0u64;
        while start.elapsed().as_secs_f64() < 1.0 {
            run();
            chunks += workload::COUNT as u64;
        }
        println!(
            "{name}: {:.0} chunks/s",
            chunks as f64 / start.elapsed().as_secs_f64()
        );
    });
}
