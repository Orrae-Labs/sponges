//! AVX2 backend: four Keccak-p[1600] states in parallel.

use crate::consts::{PLEN, RC};
use crate::types::Fn1600;
#[cfg(feature = "parallel")]
use crate::types::ParFn1600;

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;
use core::ptr;
#[cfg(feature = "parallel")]
use hybrid_array::{Array, typenum::U4};

/// x86 backend using AVX2 for four parallel states.
///
/// A single state uses the software implementation compiled with BMI1 and
/// BMI2: AVX2 has no 64-bit rotate and only 16 vector registers, so one
/// state gains nothing from them.
pub(crate) struct Backend;

impl crate::Backend for Backend {
    #[cfg(feature = "parallel")]
    type ParSize1600 = U4;

    #[inline]
    fn get_p1600<const ROUNDS: usize>() -> Fn1600 {
        // SAFETY: the backend is used only after required target feature checks
        |state| unsafe { p1600_bmi::<ROUNDS>(state) }
    }

    #[cfg(feature = "parallel")]
    #[inline]
    fn get_par_p1600<const ROUNDS: usize>() -> ParFn1600<Self> {
        // SAFETY: the backend is used only after required target feature checks
        |Array(states)| unsafe { p1600_avx2_times4::<ROUNDS>(states) }
    }
}

macro_rules! xor2 {
    ($a:expr, $b:expr) => {
        _mm256_xor_si256($a, $b)
    };
}

macro_rules! xor5 {
    ($a:expr, $b:expr, $c:expr, $d:expr, $e:expr) => {
        xor2!(xor2!(xor2!($a, $b), xor2!($c, $d)), $e)
    };
}

macro_rules! rol {
    ($x:expr, $n:literal) => {{
        let x = $x;
        _mm256_or_si256(
            _mm256_slli_epi64::<$n>(x),
            _mm256_srli_epi64::<{ 64 - $n }>(x),
        )
    }};
}

macro_rules! chi {
    ($a:expr, $b:expr, $c:expr) => {
        xor2!($a, _mm256_andnot_si256($b, $c))
    };
}

/// Keccak-p[1600] with `ROUNDS` rounds over one state, in software with the
/// BMI1 and BMI2 instructions (`andn`, `rorx`).
#[target_feature(enable = "bmi1,bmi2")]
fn p1600_bmi<const ROUNDS: usize>(state: &mut [u64; PLEN]) {
    super::super::soft::keccak_p_inline::<u64, ROUNDS>(state);
}

/// Keccak-p[1600] with `ROUNDS` rounds over four states at once.
#[target_feature(enable = "avx2")]
fn p1600_avx2_times4<const ROUNDS: usize>(states: &mut [[u64; PLEN]; 4]) {
    const { assert!(ROUNDS <= RC.len()) };

    let mut s = load(states);
    for &rc in &RC[RC.len() - ROUNDS..] {
        super::theta_rho_pi_chi!(s, xor5, xor2, rol, chi);
        s[0] = xor2!(s[0], _mm256_set1_epi64x(rc.cast_signed()));
    }
    store(states, &s);
}

/// Transposes a 4x4 block of 64-bit words held as four row vectors.
///
/// The transpose is its own inverse, so it serves both load and store.
#[target_feature(enable = "avx2")]
fn transpose4(rows: [__m256i; 4]) -> [__m256i; 4] {
    let [r0, r1, r2, r3] = rows;
    let t0 = _mm256_unpacklo_epi64(r0, r1);
    let t1 = _mm256_unpackhi_epi64(r0, r1);
    let t2 = _mm256_unpacklo_epi64(r2, r3);
    let t3 = _mm256_unpackhi_epi64(r2, r3);
    [
        _mm256_permute2x128_si256::<0x20>(t0, t2),
        _mm256_permute2x128_si256::<0x20>(t1, t3),
        _mm256_permute2x128_si256::<0x31>(t0, t2),
        _mm256_permute2x128_si256::<0x31>(t1, t3),
    ]
}

/// Loads four states into 25 vectors, lane `i` of every state in vector `i`.
#[target_feature(enable = "avx2")]
fn load(states: &[[u64; PLEN]; 4]) -> [__m256i; PLEN] {
    let mut s = [_mm256_setzero_si256(); PLEN];
    let [(c0, t0), (c1, t1), (c2, t2), (c3, t3)] = states.each_ref().map(|st| st.as_chunks::<4>());
    let (lanes, last) = s.as_chunks_mut::<4>();
    for (i, dst) in lanes.iter_mut().enumerate() {
        let rows = [&c0[i], &c1[i], &c2[i], &c3[i]].map(|row| {
            // SAFETY: `row` is a reference to four contiguous `u64`, exactly the
            // 32 bytes an unaligned 256-bit load reads.
            unsafe { _mm256_loadu_si256(ptr::from_ref(row).cast()) }
        });
        *dst = transpose4(rows);
    }
    if let ([w0], [w1], [w2], [w3], [dst]) = (t0, t1, t2, t3, last) {
        *dst = _mm256_set_epi64x(
            w3.cast_signed(),
            w2.cast_signed(),
            w1.cast_signed(),
            w0.cast_signed(),
        );
    }
    s
}

/// Stores 25 lane vectors back into four states; the inverse of [`load`].
#[target_feature(enable = "avx2")]
fn store(states: &mut [[u64; PLEN]; 4], s: &[__m256i; PLEN]) {
    let (lanes, last) = s.as_chunks::<4>();
    for (i, src) in lanes.iter().enumerate() {
        let rows = transpose4(*src);
        for (state, row) in states.iter_mut().zip(rows) {
            let (chunks, _) = state.as_chunks_mut::<4>();
            // SAFETY: `chunks[i]` is four contiguous `u64`, exactly the 32 bytes
            // an unaligned 256-bit store writes.
            unsafe { _mm256_storeu_si256(ptr::from_mut(&mut chunks[i]).cast(), row) };
        }
    }
    if let [v] = last {
        let mut words = [0u64; 4];
        // SAFETY: `words` is four contiguous `u64`, exactly the 32 bytes an
        // unaligned 256-bit store writes.
        unsafe { _mm256_storeu_si256(ptr::from_mut(&mut words).cast(), *v) };
        for (state, word) in states.iter_mut().zip(words) {
            state[PLEN - 1] = word;
        }
    }
}
