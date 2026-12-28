//! Tests for the `parallel` crate feature
#![cfg(feature = "parallel")]
use core::array;
use hybrid_array::{Array, typenum::Unsigned};
use keccak::{Backend, BackendClosure, Lane, LaneBackend, LaneClosure, State1600};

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

/// Test that states permuted as lanes match the scalar function.
#[test]
fn keccak_lanes_f1600() {
    /// Rate of SHAKE256 in words.
    const RATE: usize = 17;

    struct Closure<'a>(&'a mut usize);

    impl LaneClosure for Closure<'_> {
        #[inline(always)]
        fn call_once<B: LaneBackend>(self) {
            // Every word of every state is different, so a misplaced word cannot go unnoticed.
            let word = |state: usize, i: usize| {
                0x9e37_79b9_7f4a_7c15_u64.wrapping_mul((25 * state + i + 1) as u64)
            };
            let width = <B::Lane as Lane>::Width::USIZE;

            let mut lanes: [B::Lane; 25] =
                array::from_fn(|i| Lane::from_fn(|state| word(state, i)));
            let block: [B::Lane; RATE] = array::from_fn(|i| lanes[i]);
            B::f1600(&mut lanes);
            let digest: [B::Lane; 4] = B::f1600_one_block(&block);

            keccak::Keccak::new().with_f1600(|f1600| {
                for state in 0..width {
                    let mut expected: State1600 = array::from_fn(|i| word(state, i));
                    f1600(&mut expected);
                    assert_eq!(lanes.map(|lane| lane.to_words()[state]), expected);

                    let mut expected: State1600 =
                        array::from_fn(|i| if i < RATE { word(state, i) } else { 0 });
                    f1600(&mut expected);
                    assert_eq!(digest.map(|lane| lane.to_words()[state]), expected[..4]);
                }
            });

            let ones = lanes[3].xor(Lane::splat(u64::MAX)).to_words();
            assert!((0..width).all(|i| ones[i] == !lanes[3].to_words()[i]));
            *self.0 = width;
        }
    }

    let mut checked = 0;
    keccak::Keccak::new().with_lanes(Closure(&mut checked));
    assert!(checked > 0);
}
