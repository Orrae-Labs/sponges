//! Tests for the `parallel` crate feature
#![cfg(feature = "parallel")]
use core::array;
use hybrid_array::Array;
use keccak::{Backend, BackendClosure, State1600};

const N: usize = 50;

/// Test that we get the same result for scalar and parallel functions.
fn test_fn<B: Backend>() {
    let f1600 = B::get_f1600();
    let par_f1600 = B::get_par_f1600();

    let mut buf: [State1600; N] = array::from_fn(|i| array::from_fn(|_| i as u64));
    let expected: [State1600; N] = buf.map(|mut s| {
        f1600(&mut s);
        s
    });

    let (chunks, tail) = Array::slice_as_chunks_mut(&mut buf[..]);

    chunks.iter_mut().for_each(par_f1600);
    tail.iter_mut().for_each(f1600);

    assert_eq!(buf, expected);
}

#[test]
fn keccak_par_f1600() {
    struct Closure;

    impl BackendClosure for Closure {
        fn call_once<B: Backend>(self) {
            test_fn::<B>();
        }
    }

    keccak::Keccak::new().with_backend(Closure);
}

/// SplitMix64, so every word of every state differs.
fn splitmix64(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Test that each parallel state matches the scalar function when every word
/// of every state is distinct, so a transposition error cannot cancel out.
fn test_distinct_words<B: Backend, const ROUNDS: usize>() {
    let p1600 = B::get_p1600::<ROUNDS>();
    let par_p1600 = B::get_par_p1600::<ROUNDS>();

    let mut seed = 0x0123_4567_89AB_CDEF;
    let mut buf: [State1600; N] = array::from_fn(|_| array::from_fn(|_| splitmix64(&mut seed)));
    let expected: [State1600; N] = buf.map(|mut s| {
        p1600(&mut s);
        s
    });

    let (chunks, tail) = Array::slice_as_chunks_mut(&mut buf[..]);
    assert!(!chunks.is_empty() || tail.len() == N);

    chunks.iter_mut().for_each(par_p1600);
    tail.iter_mut().for_each(p1600);

    assert_eq!(buf, expected);
}

#[test]
fn keccak_par_p1600_distinct_words() {
    struct Closure;

    impl BackendClosure for Closure {
        fn call_once<B: Backend>(self) {
            test_distinct_words::<B, 24>();
            test_distinct_words::<B, 12>();
            test_distinct_words::<B, 1>();
        }
    }

    keccak::Keccak::new().with_backend(Closure);
}
