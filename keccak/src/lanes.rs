//! Keccak-f[1600] on several states held as lanes.

use crate::{Backend, F1600_ROUNDS, Keccak, PLEN, State1600, backends::soft};
use core::fmt::Debug;
use hybrid_array::{Array, ArraySize};

pub(crate) mod sealed {
    pub trait Sealed {}
}

/// One 64-bit word of each of the states a [`LaneBackend`] permutes together.
///
/// The operations are meant to be inlined into [`LaneClosure::call_once`], where the target
/// features of the backend are enabled.
pub trait Lane: Copy + Debug + sealed::Sealed {
    /// Number of states.
    type Width: ArraySize;

    /// Returns the lane with `word` in every state.
    #[must_use]
    fn splat(word: u64) -> Self;

    /// Returns the lane with `word(i)` in state `i`.
    ///
    /// Words are taken one at a time because a vector loaded from an array that was just written
    /// word by word stalls on store forwarding.
    #[must_use]
    fn from_fn(word: impl FnMut(usize) -> u64) -> Self;

    /// Returns the word of each state.
    #[must_use]
    fn to_words(self) -> Array<u64, Self::Width>;

    /// Returns the XOR of two lanes.
    #[must_use]
    fn xor(self, rhs: Self) -> Self;
}

/// Keccak-f\[1600\] on states held as lanes: `state[i]` is word `i` of every state.
///
/// This is the layout vector backends compute in. States built directly as lanes avoid the
/// transposition to and from [`ParState1600`](crate::ParState1600).
pub trait LaneBackend: sealed::Sealed {
    /// One word of every state.
    type Lane: Lane;

    /// Permutes every state.
    fn f1600(state: &mut [Self::Lane; PLEN]);

    /// Permutes states whose words from `RATE` on are zero and returns their first `OUT` words.
    ///
    /// This is a sponge that absorbs one padded block and squeezes a short digest. The x86
    /// backends skip the work of the first and last rounds that cannot affect the result.
    ///
    /// `RATE` can be at most 25 and `OUT` at most 5, which is checked at compile time.
    #[must_use]
    fn f1600_one_block<const RATE: usize, const OUT: usize>(
        block: &[Self::Lane; RATE],
    ) -> [Self::Lane; OUT];
}

/// Closure which operates over a [`LaneBackend`].
pub trait LaneClosure {
    /// Executes the closure with the provided backend.
    ///
    /// Mark implementations `#[inline(always)]`: the lane operations are vector instructions only
    /// when they are compiled into a caller that has the target features of the backend.
    fn call_once<B: LaneBackend>(self);
}

impl<N: ArraySize> sealed::Sealed for Array<u64, N> {}

impl<N: ArraySize> Lane for Array<u64, N>
where
    N::ArrayType<u64>: Copy,
{
    type Width = N;

    #[inline(always)]
    fn splat(word: u64) -> Self {
        Array::from_fn(|_| word)
    }

    #[inline(always)]
    fn from_fn(word: impl FnMut(usize) -> u64) -> Self {
        Array::from_fn(word)
    }

    #[inline(always)]
    fn to_words(self) -> Array<u64, N> {
        self
    }

    #[inline(always)]
    fn xor(self, rhs: Self) -> Self {
        Array::from_fn(|i| self[i] ^ rhs[i])
    }
}

/// Lanes of plain words, transposed for the parallel function of `B`.
struct Transposed<B>(core::marker::PhantomData<B>);

impl<B> sealed::Sealed for Transposed<B> {}

impl<B: Backend> LaneBackend for Transposed<B>
where
    <B::ParSize1600 as ArraySize>::ArrayType<u64>: Copy,
{
    type Lane = Array<u64, B::ParSize1600>;

    #[inline]
    fn f1600(state: &mut [Self::Lane; PLEN]) {
        let mut states: Array<State1600, B::ParSize1600> =
            Array::from_fn(|i| state.map(|lane| lane[i]));
        B::get_par_p1600::<F1600_ROUNDS>()(&mut states);
        *state = core::array::from_fn(|word| Array::from_fn(|i| states[i][word]));
    }

    #[inline]
    fn f1600_one_block<const RATE: usize, const OUT: usize>(
        block: &[Self::Lane; RATE],
    ) -> [Self::Lane; OUT] {
        const { assert!(RATE <= PLEN && OUT <= 5) };
        let mut state = [Self::Lane::splat(0); PLEN];
        state[..RATE].copy_from_slice(block);
        Self::f1600(&mut state);
        core::array::from_fn(|word| state[word])
    }
}

impl Keccak {
    /// Executes the closure with the widest [`LaneBackend`] available.
    ///
    /// Its width can differ from [`Backend::ParSize1600`]: with AVX-512 it is eight states.
    #[inline]
    // The auto-detection code will not be reached if `keccak_backend` is set.
    #[allow(unreachable_code)]
    pub fn with_lanes(&self, f: impl LaneClosure) {
        cfg_if::cfg_if!(
            if #[cfg(any(
                keccak_backend = "simd128",
                keccak_backend = "simd256",
                keccak_backend = "simd512",
            ))] {
                return f.call_once::<Transposed<crate::backends::simd::Backend>>()
            } else if #[cfg(keccak_backend = "aarch64_sha3")] {
                return f.call_once::<Transposed<crate::backends::aarch64_sha3::Backend>>()
            } else if #[cfg(keccak_backend = "soft")] {
                return f.call_once::<Transposed<soft::Backend>>()
            } else if #[cfg(all(
                target_arch = "x86_64", target_feature = "sse2",
                any(keccak_backend = "avx2", keccak_backend = "avx512"),
            ))] {
                if cfg!(keccak_backend = "avx2") {
                    return f.call_once::<crate::backends::x86::lanes::Avx2>();
                }
                return f.call_once::<crate::backends::x86::lanes::Avx512>()
            }
        );

        #[cfg(all(target_arch = "aarch64", not(target_abi = "softfloat")))]
        if self.armv8_sha3.get() {
            #[target_feature(enable = "sha3")]
            fn aarch64_sha3_inner(f: impl LaneClosure) {
                f.call_once::<Transposed<crate::backends::aarch64_sha3::Backend>>();
            }
            // SAFETY: we checked target feature availability above
            return unsafe { aarch64_sha3_inner(f) };
        }

        #[cfg(all(
            target_arch = "x86_64",
            target_feature = "sse2",
            not(any(
                keccak_backend = "soft",
                keccak_backend = "avx2",
                keccak_backend = "avx512"
            ))
        ))]
        {
            let (avx2, avx512) = self.x86;
            if avx512.get() {
                #[target_feature(enable = "avx2,avx512f,avx512vl")]
                fn avx512_inner(f: impl LaneClosure) {
                    f.call_once::<crate::backends::x86::lanes::Avx512>();
                }
                // SAFETY: we checked target feature availability above
                return unsafe { avx512_inner(f) };
            }
            if avx2.get() {
                #[target_feature(enable = "avx2,bmi1,bmi2")]
                fn avx2_inner(f: impl LaneClosure) {
                    f.call_once::<crate::backends::x86::lanes::Avx2>();
                }
                // SAFETY: we checked target feature availability above
                return unsafe { avx2_inner(f) };
            }
        }

        f.call_once::<Transposed<soft::Backend>>();
    }
}
