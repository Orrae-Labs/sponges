//! Keccak-f[1600] on states held as lanes: four with AVX2, eight with AVX-512F.

use crate::consts::{F1600_ROUNDS, PLEN, RC};
use crate::lanes::{Lane, LaneBackend, sealed::Sealed};
use core::arch::x86_64::*;
use hybrid_array::{
    Array,
    typenum::{U4, U8},
};

/// The operations of the round, on a [`Lane`] of 64-bit words.
trait RoundOps: Lane {
    fn rotate_left<const N: u32>(self) -> Self;

    /// `a ^ b ^ c ^ d ^ e`
    fn xor5(words: [Self; 5]) -> Self;

    /// `a ^ (!b & c)`
    fn chi(a: Self, b: Self, c: Self) -> Self;
}

/// One word of each of four states.
///
/// Only [`Avx2`] names this type outside the module, so values exist only where AVX2 is available.
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct Lane4(__m256i);

/// One word of each of eight states.
///
/// Only [`Avx512`] names this type outside the module, so values exist only where AVX-512F is
/// available.
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct Lane8(__m512i);

impl Sealed for Lane4 {}
impl Sealed for Lane8 {}

impl Lane for Lane4 {
    type Width = U4;

    #[inline(always)]
    fn splat(word: u64) -> Self {
        // SAFETY: a `Lane4` is created only where AVX2 is available
        Self(unsafe { _mm256_set1_epi64x(word.cast_signed()) })
    }

    #[inline(always)]
    fn from_fn(mut word: impl FnMut(usize) -> u64) -> Self {
        let mut word = |i| word(i).cast_signed();
        let (w0, w1, w2, w3) = (word(0), word(1), word(2), word(3));
        // SAFETY: a `Lane4` is created only where AVX2 is available
        Self(unsafe { _mm256_set_epi64x(w3, w2, w1, w0) })
    }

    #[inline(always)]
    fn to_words(self) -> Array<u64, U4> {
        // SAFETY: both types are 32 bytes of plain data
        Array(unsafe { core::mem::transmute::<__m256i, [u64; 4]>(self.0) })
    }

    #[inline(always)]
    fn xor(self, rhs: Self) -> Self {
        // SAFETY: a `Lane4` exists only where AVX2 is available
        Self(unsafe { _mm256_xor_si256(self.0, rhs.0) })
    }
}

impl RoundOps for Lane4 {
    #[inline(always)]
    fn rotate_left<const N: u32>(self) -> Self {
        const { assert!(0 < N && N < 64) };
        // SAFETY: a `Lane4` exists only where AVX2 is available
        Self(unsafe {
            _mm256_or_si256(
                _mm256_sll_epi64(self.0, _mm_cvtsi32_si128(N.cast_signed())),
                _mm256_srl_epi64(self.0, _mm_cvtsi32_si128((64 - N).cast_signed())),
            )
        })
    }

    #[inline(always)]
    fn xor5([a, b, c, d, e]: [Self; 5]) -> Self {
        a.xor(b).xor(c.xor(d)).xor(e)
    }

    #[inline(always)]
    fn chi(a: Self, b: Self, c: Self) -> Self {
        // SAFETY: a `Lane4` exists only where AVX2 is available
        a.xor(Self(unsafe { _mm256_andnot_si256(b.0, c.0) }))
    }
}

impl Lane for Lane8 {
    type Width = U8;

    #[inline(always)]
    fn splat(word: u64) -> Self {
        // SAFETY: a `Lane8` is created only where AVX-512F is available
        Self(unsafe { _mm512_set1_epi64(word.cast_signed()) })
    }

    #[inline(always)]
    fn from_fn(mut word: impl FnMut(usize) -> u64) -> Self {
        let mut word = |i| word(i).cast_signed();
        let (w0, w1, w2, w3) = (word(0), word(1), word(2), word(3));
        let (w4, w5, w6, w7) = (word(4), word(5), word(6), word(7));
        // SAFETY: a `Lane8` is created only where AVX-512F is available
        Self(unsafe { _mm512_set_epi64(w7, w6, w5, w4, w3, w2, w1, w0) })
    }

    #[inline(always)]
    fn to_words(self) -> Array<u64, U8> {
        // SAFETY: both types are 64 bytes of plain data
        Array(unsafe { core::mem::transmute::<__m512i, [u64; 8]>(self.0) })
    }

    #[inline(always)]
    fn xor(self, rhs: Self) -> Self {
        // SAFETY: a `Lane8` exists only where AVX-512F is available
        Self(unsafe { _mm512_xor_si512(self.0, rhs.0) })
    }
}

impl RoundOps for Lane8 {
    #[inline(always)]
    fn rotate_left<const N: u32>(self) -> Self {
        // SAFETY: a `Lane8` exists only where AVX-512F is available
        Self(unsafe { _mm512_rolv_epi64(self.0, _mm512_set1_epi64(i64::from(N))) })
    }

    #[inline(always)]
    fn xor5([a, b, c, d, e]: [Self; 5]) -> Self {
        /// Truth table of `a ^ b ^ c`.
        const XOR3: i32 = 0x96;
        // SAFETY: a `Lane8` exists only where AVX-512F is available
        Self(unsafe {
            let abc = _mm512_ternarylogic_epi64::<XOR3>(a.0, b.0, c.0);
            _mm512_ternarylogic_epi64::<XOR3>(abc, d.0, e.0)
        })
    }

    #[inline(always)]
    fn chi(a: Self, b: Self, c: Self) -> Self {
        /// Truth table of `a ^ (!b & c)`.
        const CHI: i32 = 0xD2;
        // SAFETY: a `Lane8` exists only where AVX-512F is available
        Self(unsafe { _mm512_ternarylogic_epi64::<CHI>(a.0, b.0, c.0) })
    }
}

// The functions below name every word and update the state in place. With index loops or a returned
// state, LLVM keeps the words in memory instead of registers. Closures passed to
// `core::array::from_fn` are compiled without the target features of the caller.

/// The values theta XORs into each column.
#[inline(always)]
fn theta<L: RoundOps>(state: &[L; PLEN]) -> [L; 5] {
    let c0 = L::xor5([state[0], state[5], state[10], state[15], state[20]]);
    let c1 = L::xor5([state[1], state[6], state[11], state[16], state[21]]);
    let c2 = L::xor5([state[2], state[7], state[12], state[17], state[22]]);
    let c3 = L::xor5([state[3], state[8], state[13], state[18], state[23]]);
    let c4 = L::xor5([state[4], state[9], state[14], state[19], state[24]]);
    [
        c4.xor(c1.rotate_left::<1>()),
        c0.xor(c2.rotate_left::<1>()),
        c1.xor(c3.rotate_left::<1>()),
        c2.xor(c4.rotate_left::<1>()),
        c3.xor(c0.rotate_left::<1>()),
    ]
}

/// Chi on one row.
#[inline(always)]
fn chi<L: RoundOps>([b0, b1, b2, b3, b4]: [L; 5]) -> [L; 5] {
    [
        L::chi(b0, b1, b2),
        L::chi(b1, b2, b3),
        L::chi(b2, b3, b4),
        L::chi(b3, b4, b0),
        L::chi(b4, b0, b1),
    ]
}

/// The words that rho and pi move to the first row: the diagonal of the state.
#[inline(always)]
fn diagonal<L: RoundOps>(state: &[L; PLEN], d: &[L; 5]) -> [L; 5] {
    [
        state[0].xor(d[0]),
        state[6].xor(d[1]).rotate_left::<44>(),
        state[12].xor(d[2]).rotate_left::<43>(),
        state[18].xor(d[3]).rotate_left::<21>(),
        state[24].xor(d[4]).rotate_left::<14>(),
    ]
}

/// One round. Each row lists the words that rho and pi (FIPS 202 sections 3.2.2 and 3.2.3) move to
/// it.
#[inline(always)]
fn round<L: RoundOps>(state: &mut [L; PLEN], rc: u64) {
    let d = theta(state);
    let row0 = diagonal(state, &d);
    let row1 = [
        state[3].xor(d[3]).rotate_left::<28>(),
        state[9].xor(d[4]).rotate_left::<20>(),
        state[10].xor(d[0]).rotate_left::<3>(),
        state[16].xor(d[1]).rotate_left::<45>(),
        state[22].xor(d[2]).rotate_left::<61>(),
    ];
    let row2 = [
        state[1].xor(d[1]).rotate_left::<1>(),
        state[7].xor(d[2]).rotate_left::<6>(),
        state[13].xor(d[3]).rotate_left::<25>(),
        state[19].xor(d[4]).rotate_left::<8>(),
        state[20].xor(d[0]).rotate_left::<18>(),
    ];
    let row3 = [
        state[4].xor(d[4]).rotate_left::<27>(),
        state[5].xor(d[0]).rotate_left::<36>(),
        state[11].xor(d[1]).rotate_left::<10>(),
        state[17].xor(d[2]).rotate_left::<15>(),
        state[23].xor(d[3]).rotate_left::<56>(),
    ];
    let row4 = [
        state[2].xor(d[2]).rotate_left::<62>(),
        state[8].xor(d[3]).rotate_left::<55>(),
        state[14].xor(d[4]).rotate_left::<39>(),
        state[15].xor(d[0]).rotate_left::<41>(),
        state[21].xor(d[1]).rotate_left::<2>(),
    ];
    [state[0], state[1], state[2], state[3], state[4]] = chi(row0);
    [state[5], state[6], state[7], state[8], state[9]] = chi(row1);
    [state[10], state[11], state[12], state[13], state[14]] = chi(row2);
    [state[15], state[16], state[17], state[18], state[19]] = chi(row3);
    [state[20], state[21], state[22], state[23], state[24]] = chi(row4);
    state[0] = state[0].xor(L::splat(rc));
}

#[inline(always)]
fn f1600<L: RoundOps>(state: &mut [L; PLEN]) {
    super::align_frame::<L>();
    // Copying the array as a whole is a `memcpy`, whose stores do not forward to vector loads.
    let mut lanes = [L::splat(0); PLEN];
    for (lane, word) in lanes.iter_mut().zip(state.iter()) {
        *lane = *word;
    }
    for rc in RC {
        round(&mut lanes, rc);
    }
    for (word, lane) in state.iter_mut().zip(lanes) {
        *word = lane;
    }
}

#[inline(always)]
fn f1600_one_block<L: RoundOps, const RATE: usize, const OUT: usize>(
    block: &[L; RATE],
) -> [L; OUT] {
    const { assert!(RATE <= PLEN && OUT <= 5) };
    super::align_frame::<L>();
    let mut lanes = [L::splat(0); PLEN];
    for (lane, word) in lanes.iter_mut().zip(block) {
        *lane = *word;
    }
    // Outside the loop, so that the operations on zero lanes fold away.
    round(&mut lanes, RC[0]);
    for rc in &RC[1..F1600_ROUNDS - 1] {
        round(&mut lanes, *rc);
    }
    let mut row = chi(diagonal(&lanes, &theta(&lanes)));
    row[0] = row[0].xor(L::splat(RC[F1600_ROUNDS - 1]));
    let mut digest = [L::splat(0); OUT];
    for (word, lane) in digest.iter_mut().zip(row) {
        *word = lane;
    }
    digest
}

macro_rules! impl_backend {
    ($(#[$doc:meta])* $backend:ident, $lane:ident, $features:literal) => {
        $(#[$doc])*
        pub(crate) struct $backend;

        impl Sealed for $backend {}

        impl LaneBackend for $backend {
            type Lane = $lane;

            #[inline]
            fn f1600(state: &mut [Self::Lane; PLEN]) {
                #[inline(never)]
                #[target_feature(enable = $features)]
                fn inner(state: &mut [$lane; PLEN]) {
                    f1600(state);
                }
                // SAFETY: the backend is used only after required target feature checks
                unsafe { inner(state) }
            }

            #[inline]
            fn f1600_one_block<const RATE: usize, const OUT: usize>(
                block: &[Self::Lane; RATE],
            ) -> [Self::Lane; OUT] {
                #[inline(never)]
                #[target_feature(enable = $features)]
                fn inner<const RATE: usize, const OUT: usize>(
                    block: &[$lane; RATE],
                ) -> [$lane; OUT] {
                    f1600_one_block(block)
                }
                // SAFETY: the backend is used only after required target feature checks
                unsafe { inner(block) }
            }
        }
    };
}

impl_backend!(
    /// Four states with AVX2.
    Avx2,
    Lane4,
    "avx2"
);
impl_backend!(
    /// Eight states with AVX-512F.
    Avx512,
    Lane8,
    "avx512f"
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::soft::keccak_p;
    use hybrid_array::typenum::Unsigned;

    /// Word `word` of state `i`, different for every pair.
    fn input(i: usize, word: usize) -> u64 {
        0x9e37_79b9_7f4a_7c15_u64.wrapping_mul((PLEN * i + word + 1) as u64)
    }

    fn check<B: LaneBackend>() {
        const RATE: usize = 17;
        let width = <B::Lane as Lane>::Width::USIZE;
        let block: [B::Lane; RATE] = core::array::from_fn(|w| B::Lane::from_fn(|i| input(i, w)));

        let mut state: [B::Lane; PLEN] =
            core::array::from_fn(|w| B::Lane::from_fn(|i| input(i, w)));
        B::f1600(&mut state);
        let out: [B::Lane; 5] = B::f1600_one_block(&block);
        let short: [B::Lane; 2] = B::f1600_one_block(&block);

        for i in 0..width {
            let mut expected = core::array::from_fn(|w| input(i, w));
            keccak_p::<u64, F1600_ROUNDS>(&mut expected);
            assert_eq!(state.map(|lane| lane.to_words()[i]), expected);

            let mut expected = core::array::from_fn(|w| if w < RATE { input(i, w) } else { 0 });
            keccak_p::<u64, F1600_ROUNDS>(&mut expected);
            assert_eq!(out.map(|lane| lane.to_words()[i]), expected[..5]);
            assert_eq!(short.map(|lane| lane.to_words()[i]), expected[..2]);
        }
    }

    #[test]
    fn avx2_matches_the_portable_code() {
        if crate::x86_avx2::get() {
            check::<Avx2>();
        }
    }

    #[test]
    fn avx512_matches_the_portable_code() {
        if crate::x86_avx512::get() {
            check::<Avx512>();
        }
    }
}
