// PoC for finding S1: units u and u + 2^59 share PRG inputs (block index 32u wraps mod 2^64).
use tpow::{Model, Params};
fn main() {
    let p = Params::V1;
    let model = Model::generate(p, core::array::from_fn(|i| i as u8));
    let n = (p.m * p.e) as usize;
    let (mut a, mut b) = (vec![0i8; n], vec![0i8; n]);
    for (u0, u1) in [(0u64, 1u64 << 59), (7, 7 + (1u64 << 59)), ((1u64 << 59) - 1, (1u64 << 60) - 1)] {
        model.input_rows(u0, &mut a);
        model.input_rows(u1, &mut b);
        let y = model.unit_outputs(&[u0, u1]);
        println!("unit {u0:>20} vs {u1:>20}: inputs identical = {}, head outputs y identical = {}", a == b, y[0] == y[1]);
    }
    let d = model.unit_digests(&[0, 1u64 << 59]);
    println!("digests still differ (u is hashed): {}", d[0] != d[1]);
}
