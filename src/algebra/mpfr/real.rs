use super::precision::default_precision;
use num_traits::{FromPrimitive, Num, One, Signed, Zero};
use rug::Float as RugFloat;
use std::cmp::Ordering;
use std::ops::{
    Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Rem, RemAssign, Sub, SubAssign,
};

/// An MPFR float that owns its `rug::Float`.
///
/// Until 2026-11-28 this was a `Copy` handle (`u32`) into a thread-local
/// append-only arena, and every arithmetic result pushed a new entry that
/// was never freed: an 81-variable SDP grew by ~300 MB/s and was OOM-killed.
/// Owning the value means it is freed when dropped. The type is `Clone`,
/// not `Copy`; the solver's generic code clones where it needs a second use.
#[derive(Clone)]
pub struct MpfrFloat(pub(crate) RugFloat);

impl MpfrFloat {
    pub fn from_rug(f: RugFloat) -> Self {
        MpfrFloat(f)
    }

    pub fn as_rug(&self) -> RugFloat {
        self.0.clone()
    }

    /// Borrow the underlying `rug::Float` without cloning it.
    pub fn as_rug_ref(&self) -> &RugFloat {
        &self.0
    }

    pub fn into_rug(self) -> RugFloat {
        self.0
    }

    pub fn zero_with_prec(prec: u32) -> Self {
        MpfrFloat(RugFloat::new(prec))
    }

    pub fn with_val<V>(value: V) -> Self
    where
        RugFloat: rug::Assign<V>,
    {
        let mut f = RugFloat::new(default_precision());
        rug::Assign::assign(&mut f, value);
        MpfrFloat(f)
    }

    pub fn to_f64(&self) -> f64 {
        self.0.to_f64()
    }

    pub fn prec(&self) -> u32 {
        self.0.prec()
    }

    /// Raise this value's precision to at least `p` bits. Raising the
    /// precision of an MPFR value is exact, so this never rounds.
    #[inline]
    fn widen_to(&mut self, p: u32) {
        if self.0.prec() < p {
            self.0.set_prec(p);
        }
    }
}

// Each binary op reuses the left operand's allocation. The result is
// rounded once to max(prec(a), prec(b)), exactly as
// `RugFloat::with_val(max_prec, a op b)` did: widening `self` first is
// exact, and the compound-assign op then rounds to self's precision.
macro_rules! impl_binop {
    ($Tr:ident, $f:ident, $TrA:ident, $fa:ident, $op:tt) => {
        impl $Tr for MpfrFloat {
            type Output = Self;
            #[inline]
            fn $f(mut self, rhs: Self) -> Self {
                self.widen_to(rhs.0.prec());
                self.0 $op &rhs.0;
                self
            }
        }
        impl<'a> $Tr<&'a MpfrFloat> for MpfrFloat {
            type Output = Self;
            #[inline]
            fn $f(mut self, rhs: &'a MpfrFloat) -> Self {
                self.widen_to(rhs.0.prec());
                self.0 $op &rhs.0;
                self
            }
        }
        impl $TrA for MpfrFloat {
            #[inline]
            fn $fa(&mut self, rhs: Self) {
                self.widen_to(rhs.0.prec());
                self.0 $op &rhs.0;
            }
        }
        impl<'a> $TrA<&'a MpfrFloat> for MpfrFloat {
            #[inline]
            fn $fa(&mut self, rhs: &'a MpfrFloat) {
                self.widen_to(rhs.0.prec());
                self.0 $op &rhs.0;
            }
        }
    };
}

impl_binop!(Add, add, AddAssign, add_assign, +=);
impl_binop!(Sub, sub, SubAssign, sub_assign, -=);
impl_binop!(Mul, mul, MulAssign, mul_assign, *=);
impl_binop!(Div, div, DivAssign, div_assign, /=);

impl Rem for MpfrFloat {
    type Output = Self;
    #[inline]
    fn rem(mut self, rhs: Self) -> Self {
        self.widen_to(rhs.0.prec());
        self.0.remainder_round(&rhs.0, rug::float::Round::Nearest);
        self
    }
}

impl RemAssign for MpfrFloat {
    #[inline]
    fn rem_assign(&mut self, rhs: Self) {
        self.widen_to(rhs.0.prec());
        self.0.remainder_round(&rhs.0, rug::float::Round::Nearest);
    }
}

impl Neg for MpfrFloat {
    type Output = Self;
    #[inline]
    fn neg(mut self) -> Self {
        self.0 = -self.0;
        self
    }
}

impl PartialEq for MpfrFloat {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        { let (a, b) = (&self.0, &other.0); a == b }
    }
}

impl PartialOrd for MpfrFloat {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        { let (a, b) = (&self.0, &other.0); a.partial_cmp(b) }
    }
}

impl Zero for MpfrFloat {
    #[inline]
    fn zero() -> Self { MpfrFloat(RugFloat::with_val(default_precision(), 0)) }
    #[inline]
    fn is_zero(&self) -> bool { self.0.is_zero() }
}

impl One for MpfrFloat {
    #[inline]
    fn one() -> Self { MpfrFloat(RugFloat::with_val(default_precision(), 1)) }
}

impl Default for MpfrFloat {
    #[inline]
    fn default() -> Self { Self::zero() }
}

#[derive(Debug, Clone)]
pub struct ParseMpfrError(String);

impl std::fmt::Display for ParseMpfrError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MpfrFloat parse error: {}", self.0)
    }
}

impl std::error::Error for ParseMpfrError {}

impl Num for MpfrFloat {
    type FromStrRadixErr = ParseMpfrError;
    fn from_str_radix(s: &str, radix: u32) -> Result<Self, Self::FromStrRadixErr> {
        RugFloat::parse_radix(s, radix as i32)
            .map(|incomplete| {
                MpfrFloat(RugFloat::with_val(default_precision(), incomplete))
            })
            .map_err(|e| ParseMpfrError(format!("{e}")))
    }
}

impl Signed for MpfrFloat {
    #[inline]
    fn abs(&self) -> Self {
        let val = self.0.clone().abs();
        MpfrFloat(val)
    }
    #[inline]
    fn abs_sub(&self, other: &Self) -> Self {
        if self <= other { Self::zero() } else { self.clone() - other }
    }
    #[inline]
    fn signum(&self) -> Self {
        let (is_z, is_n) = (self.0.is_zero(), self.0.is_sign_negative());
        if is_z { Self::zero() }
        else if is_n { -Self::one() }
        else { Self::one() }
    }
    #[inline]
    fn is_positive(&self) -> bool {
        !self.0.is_zero() && !self.0.is_sign_negative()
    }
    #[inline]
    fn is_negative(&self) -> bool {
        !self.0.is_zero() && self.0.is_sign_negative()
    }
}

impl FromPrimitive for MpfrFloat {
    fn from_i64(n: i64) -> Option<Self> { Some(MpfrFloat(RugFloat::with_val(default_precision(), n))) }
    fn from_u64(n: u64) -> Option<Self> { Some(MpfrFloat(RugFloat::with_val(default_precision(), n))) }
    fn from_isize(n: isize) -> Option<Self> { Self::from_i64(n as i64) }
    fn from_usize(n: usize) -> Option<Self> { Self::from_u64(n as u64) }
    fn from_i32(n: i32) -> Option<Self> { Self::from_i64(n as i64) }
    fn from_u32(n: u32) -> Option<Self> { Self::from_u64(n as u64) }
    fn from_f32(f: f32) -> Option<Self> { Some(MpfrFloat(RugFloat::with_val(default_precision(), f))) }
    fn from_f64(f: f64) -> Option<Self> { Some(MpfrFloat(RugFloat::with_val(default_precision(), f))) }
}

impl From<f64> for MpfrFloat { fn from(f: f64) -> Self { Self::from_f64(f).unwrap() } }
impl From<i64> for MpfrFloat { fn from(n: i64) -> Self { Self::from_i64(n).unwrap() } }
impl From<RugFloat> for MpfrFloat { fn from(f: RugFloat) -> Self { MpfrFloat(f) } }

impl std::fmt::Debug for MpfrFloat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MpfrFloat({})", self.0)
    }
}

impl std::fmt::Display for MpfrFloat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&self.0, f)
    }
}

// Formatted from MPFR's own decimal digits, never through f64. Follows the
// `std` semantics for f64: `{:.Ne}` gives N digits after the point, `{:e}`
// gives the shortest digit string (here: the value's full precision with
// trailing zeros removed), exponent written as `e-5` / `e5`, and
// width/fill/alignment/sign flags honoured. This used to call `to_f64()`,
// which silently printed every `{:e}` value at 16 digits.
impl std::fmt::LowerExp for MpfrFloat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let x = &self.0;
        let neg = x.is_sign_negative() && !x.is_nan();
        let body = if x.is_nan() {
            "NaN".to_string()
        } else if x.is_infinite() {
            "inf".to_string()
        } else {
            // digits needed to represent the value: floor(prec * log10 2) + 2,
            // with log10 2 ~ 30103/100000 in integer arithmetic.
            let full = (x.prec() as usize * 30103) / 100000 + 2;
            let ndig = f.precision().map(|p| p + 1).unwrap_or(full);
            let (mut mant, exp10) = if x.is_zero() {
                ("0".repeat(ndig), 0i64)
            } else {
                let (_, m, e) = x.to_sign_string_exp(10, Some(ndig));
                // value = 0.m * 10^e, so the scientific exponent is e - 1
                (m, e.map(|e| e as i64 - 1).unwrap_or(0))
            };
            if f.precision().is_none() {
                while mant.len() > 1 && mant.ends_with('0') {
                    mant.pop();
                }
            }
            let (lead, rest) = mant.split_at(1);
            if rest.is_empty() {
                format!("{lead}e{exp10}")
            } else {
                format!("{lead}.{rest}e{exp10}")
            }
        };
        let sign = if neg { "-" } else if f.sign_plus() { "+" } else { "" };
        let len = sign.chars().count() + body.chars().count();
        let width = f.width().unwrap_or(0);
        if len >= width {
            return write!(f, "{sign}{body}");
        }
        let padn = width - len;
        if f.sign_aware_zero_pad() {
            return write!(f, "{sign}{}{body}", "0".repeat(padn));
        }
        let fill = f.fill().to_string();
        let (l, r) = match f.align() {
            Some(std::fmt::Alignment::Left) => (0, padn),
            Some(std::fmt::Alignment::Center) => (padn / 2, padn - padn / 2),
            _ => (padn, 0),
        };
        write!(f, "{}{sign}{body}{}", fill.repeat(l), fill.repeat(r))
    }
}

impl crate::algebra::transcendental::BitWidthDiagnostic for MpfrFloat {
    #[inline]
    fn bit_width(&self) -> (u64, u64) {
        (self.0.prec() as u64, 0)
    }
}

impl num_traits::ToPrimitive for MpfrFloat {
    fn to_i64(&self) -> Option<i64> { Some(self.to_f64() as i64) }
    fn to_u64(&self) -> Option<u64> { Some(self.to_f64() as u64) }
    fn to_isize(&self) -> Option<isize> { Some(self.to_f64() as isize) }
    fn to_usize(&self) -> Option<usize> { Some(self.to_f64() as usize) }
    fn to_f64(&self) -> Option<f64> { Some(self.to_f64()) }
}

impl num_traits::NumCast for MpfrFloat {
    fn from<T: num_traits::ToPrimitive>(n: T) -> Option<Self> {
        n.to_f64().and_then(|v| Self::from_f64(v))
    }
}
