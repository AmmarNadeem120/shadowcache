use shadowcache_core::{PolicyConfig, ReplayEvent, ShadowCachePolicy};
use std::time::Instant;

fn lcg(s: &mut u64) -> u64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *s >> 33
}

fn bench_regime(label: &str, w: usize, b: usize, c_p: usize, sample_k: Option<usize>, n_docs: i32) {
    let mut policy = ShadowCachePolicy::new(PolicyConfig {
        semantic_cap: b,
        prefix_cap: c_p,
        window_size: w,
        margin_p_mult: 1.0,
        eval_interval: 1,
        sample_k,
        require_recent_nonharm: false,
    });
    let mut rng = 42_u64;
    let total = 2500;
    for _ in 0..(w + b * 2) {
        let d = (lcg(&mut rng) % (n_docs as u64)) as i32;
        let q = (lcg(&mut rng) % 16) as i32;
        let ev = ReplayEvent {
            document_id: d,
            key_id: d * 100 + q + 1,
            prefix_cost: 8.0,
            base_cost: 1.0,
        };
        if policy.is_hit(ev.key_id) {
            policy.on_hit(ev);
        } else {
            let _ = policy.on_miss(ev);
        }
    }
    let dec0 = policy.decisions_made;
    let t0 = Instant::now();
    for _ in 0..total {
        let d = (lcg(&mut rng) % (n_docs as u64)) as i32;
        let q = (lcg(&mut rng) % 16) as i32;
        let ev = ReplayEvent {
            document_id: d,
            key_id: d * 100 + q + 1,
            prefix_cost: 8.0,
            base_cost: 1.0,
        };
        if policy.is_hit(ev.key_id) {
            policy.on_hit(ev);
        } else {
            let _ = policy.on_miss(ev);
        }
    }
    let dt_us = t0.elapsed().as_secs_f64() * 1e6;
    let decs = (policy.decisions_made - dec0).max(1);
    println!(
        "{label:30} | W={w:4} B={b:4} k={:?} | decisions={decs:4} | {:.2} us/decision | HHI={:.3}",
        sample_k,
        dt_us / (decs as f64),
        policy.doc_hhi()
    );
}

fn main() {
    bench_regime("Small exact (B=16)", 256, 16, 4, None, 8);
    bench_regime("Medium sampled (B=256, k=16)", 512, 256, 16, Some(16), 64);
    bench_regime("Large sampled (B=1024, k=16)", 512, 1024, 32, Some(16), 128);
}
