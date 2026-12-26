//! Exact-arithmetic expression engine: a faithful Rust port of the
//! STANBEYOND Labs Calculator engine (`calc-engine.js`, pure recursive
//! descent, no eval), upgraded so rational-closed arithmetic stays exact.
//!
//! Grammar and behaviour mirror the JS original: `+ - * / % ^ !`,
//! parentheses, implicit multiplication (`2pi`, `2(3+4)`, `(2)(3)`,
//! `2sin(30)`, `3!2`), right-associative power binding tighter than unary
//! minus (`-3^2 = -(3^2)`, `2^-3` allowed), degree trig by default,
//! functions sin/cos/tan/asin/acos/atan/sqrt/cbrt/ln/log/log2/exp/abs/
//! floor/ceil/round/ncr/npr/gcd/lcm/gamma, constants pi/e/tau/phi, and
//! the unicode operators `× ÷ − √ π`. `%` is binary modulo, exactly as in
//! the JS (there is no percent postfix). Errors fail closed: division or
//! modulo by zero, unknown identifiers, domain errors, arity errors,
//! trailing garbage, and non-finite results are all `Err`.
//!
//! Exactness upgrade over the JS (which is f64 throughout): decimal
//! literals parse as exact rationals (`0.1 = 1/10`), and `+ - * / %`,
//! integer powers, factorial of a non-negative integer, ncr/npr/gcd/lcm,
//! abs/floor/ceil/round, and sqrt of a perfect-square rational all stay
//! exact while they fit in `i128`. This is the grounding property: a
//! result reported exact is mathematically exact, so `0.1 + 0.2` is
//! exactly `3/10`, never `0.30000000000000004`.
//!
//! Where f64 remains, and why:
//! - Constants pi/e/tau/phi and every transcendental (trig and inverse
//!   trig, ln/log/log2/exp, gamma, non-integer factorial): the values are
//!   generally irrational, so no rational representation exists.
//! - sqrt of a non-square rational, cbrt, and non-integer powers: same
//!   reason (results are generally irrational).
//! - Overflow fallback: exact results that exceed `i128` (e.g. `10^39`,
//!   `34!`, huge ncr) degrade to the f64 value the JS engine would have
//!   produced, flagged approximate via `CalcValue::exact == None`.
//! - Literals with more precision/range than `i128` rationals can hold
//!   (very long decimals, huge exponents) parse as f64 approximations.
//!
//! Deliberate divergences from the JS, all fail-closed or exactness-driven:
//! - `log2(...)` works here. In the JS tokenizer identifiers are
//!   alpha-only, so `log2` splits into `log` + `2` and always errors,
//!   despite `log2` being in its function table.
//! - Non-finite results (e.g. `exp(1000)`, `1e400`) are `Err` here; the JS
//!   `evaluate` returns Infinity and only `formatResult` throws.
//!   `format_f64_result` therefore renders non-finite input as
//!   `NaN`/`Infinity`/`-Infinity` instead of throwing.
//! - Exact inputs are judged exactly for integer-only operations:
//!   `ncr(5.0000000001, 2)` errors here, where the JS f64 tolerance
//!   (`1e-9`) would round and accept. Approximate inputs keep the JS
//!   tolerances. Likewise an exact non-integer factorial uses gamma even
//!   if it lies within `1e-12` of an integer.
//! - The JS `vars` argument and global angle-mode state are not ported:
//!   the API contract has no variables (unknown identifiers error), and
//!   angle mode is the `degrees` parameter of [`eval_expression_angles`].
//! - Recursion depth is capped (128) so adversarial nesting errors
//!   instead of overflowing the stack; the JS would stack-overflow.

/// An exact rational number, always gcd-reduced with `den > 0`.
/// Zero is represented as `0/1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rational {
    pub num: i128,
    pub den: i128,
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

impl Rational {
    /// Build a reduced rational. `None` if `den == 0` or the reduced
    /// value does not fit in `i128` numerator/denominator.
    pub fn new(num: i128, den: i128) -> Option<Self> {
        if den == 0 {
            return None;
        }
        if num == 0 {
            return Some(Rational { num: 0, den: 1 });
        }
        let g = gcd_u128(num.unsigned_abs(), den.unsigned_abs());
        let n_mag = num.unsigned_abs() / g;
        let d_mag = den.unsigned_abs() / g;
        let den_out = i128::try_from(d_mag).ok()?;
        let negative = (num < 0) ^ (den < 0);
        let num_out = if negative {
            if n_mag == (1u128 << 127) {
                i128::MIN
            } else {
                -(i128::try_from(n_mag).ok()?)
            }
        } else {
            i128::try_from(n_mag).ok()?
        };
        Some(Rational {
            num: num_out,
            den: den_out,
        })
    }

    pub fn from_i128(n: i128) -> Self {
        Rational { num: n, den: 1 }
    }

    pub fn to_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }

    pub fn is_integer(self) -> bool {
        self.den == 1
    }

    pub fn checked_add(self, o: Self) -> Option<Self> {
        // Divide denominators by their gcd first to minimise overflow.
        let g = gcd_u128(self.den as u128, o.den as u128) as i128;
        let num = self
            .num
            .checked_mul(o.den / g)?
            .checked_add(o.num.checked_mul(self.den / g)?)?;
        let den = (self.den / g).checked_mul(o.den)?;
        Rational::new(num, den)
    }

    pub fn checked_sub(self, o: Self) -> Option<Self> {
        let g = gcd_u128(self.den as u128, o.den as u128) as i128;
        let num = self
            .num
            .checked_mul(o.den / g)?
            .checked_sub(o.num.checked_mul(self.den / g)?)?;
        let den = (self.den / g).checked_mul(o.den)?;
        Rational::new(num, den)
    }

    pub fn checked_mul(self, o: Self) -> Option<Self> {
        // Cross-cancel before multiplying to minimise overflow.
        let g1 = gcd_u128(self.num.unsigned_abs(), o.den as u128) as i128;
        let g2 = gcd_u128(o.num.unsigned_abs(), self.den as u128) as i128;
        let num = (self.num / g1).checked_mul(o.num / g2)?;
        let den = (self.den / g2).checked_mul(o.den / g1)?;
        Rational::new(num, den)
    }

    pub fn checked_div(self, o: Self) -> Option<Self> {
        if o.num == 0 {
            return None;
        }
        let recip = Rational::new(o.den, o.num)?;
        self.checked_mul(recip)
    }

    pub fn checked_neg(self) -> Option<Self> {
        Some(Rational {
            num: self.num.checked_neg()?,
            den: self.den,
        })
    }

    /// Integer power. `0^0 = 1` (as in JS `Math.pow`); `0` to a negative
    /// exponent is `None`, as is any `i128` overflow.
    pub fn checked_pow(self, exp: i32) -> Option<Self> {
        if exp == 0 {
            return Some(Rational::from_i128(1));
        }
        if self.num == 0 {
            return if exp < 0 {
                None
            } else {
                Some(Rational::from_i128(0))
            };
        }
        let base = if exp < 0 {
            Rational::new(self.den, self.num)?
        } else {
            self
        };
        let e = exp.unsigned_abs();
        let num = base.num.checked_pow(e)?;
        let den = base.den.checked_pow(e)?;
        Rational::new(num, den)
    }

    /// Mathematical floor as an integer (denominator is positive).
    fn floor_int(self) -> i128 {
        self.num.div_euclid(self.den)
    }

    fn ceil_int(self) -> i128 {
        let q = self.num.div_euclid(self.den);
        if self.num.rem_euclid(self.den) == 0 {
            q
        } else {
            q + 1
        }
    }

    /// JS `Math.round`: halves round toward positive infinity.
    fn round_int(self) -> i128 {
        let q = self.num.div_euclid(self.den);
        let r = self.num.rem_euclid(self.den); // 0 <= r < den
        if r >= self.den - r {
            q + 1
        } else {
            q
        }
    }
}

/// A calculator value: an f64 magnitude plus, when the value is known
/// exactly, its exact rational form. `exact == Some(r)` guarantees
/// `value == r.to_f64()` and that `r` is the true mathematical result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalcValue {
    pub exact: Option<Rational>,
    pub value: f64,
}

impl CalcValue {
    pub fn exact(r: Rational) -> Self {
        CalcValue {
            exact: Some(r),
            value: r.to_f64(),
        }
    }

    pub fn approx(v: f64) -> Self {
        CalcValue {
            exact: None,
            value: v,
        }
    }

    pub fn from_i128(n: i128) -> Self {
        CalcValue::exact(Rational::from_i128(n))
    }

    pub fn is_exact(&self) -> bool {
        self.exact.is_some()
    }

    pub fn add(self, o: Self) -> Self {
        if let (Some(a), Some(b)) = (self.exact, o.exact) {
            if let Some(r) = a.checked_add(b) {
                return CalcValue::exact(r);
            }
        }
        CalcValue::approx(self.value + o.value)
    }

    pub fn sub(self, o: Self) -> Self {
        if let (Some(a), Some(b)) = (self.exact, o.exact) {
            if let Some(r) = a.checked_sub(b) {
                return CalcValue::exact(r);
            }
        }
        CalcValue::approx(self.value - o.value)
    }

    pub fn mul(self, o: Self) -> Self {
        if let (Some(a), Some(b)) = (self.exact, o.exact) {
            if let Some(r) = a.checked_mul(b) {
                return CalcValue::exact(r);
            }
        }
        CalcValue::approx(self.value * o.value)
    }

    pub fn div(self, o: Self) -> Result<Self, String> {
        if o.value == 0.0 {
            return Err("division by zero".to_string());
        }
        if let (Some(a), Some(b)) = (self.exact, o.exact) {
            if let Some(r) = a.checked_div(b) {
                return Ok(CalcValue::exact(r));
            }
        }
        let v = self.value / o.value;
        if !v.is_finite() {
            return Err("result is not finite".to_string());
        }
        Ok(CalcValue::approx(v))
    }

    pub fn neg(self) -> Self {
        if let Some(a) = self.exact {
            if let Some(r) = a.checked_neg() {
                return CalcValue::exact(r);
            }
        }
        CalcValue::approx(-self.value)
    }

    /// Power. Exact when the base is exact and the exponent is an exact
    /// integer whose result fits `i128`; otherwise f64. Errors on domain
    /// violations (`0` to a negative power, negative base to a fractional
    /// power) and on non-finite results.
    pub fn pow(self, o: Self) -> Result<Self, String> {
        if let (Some(base), Some(exp)) = (self.exact, o.exact) {
            if exp.is_integer() {
                if base.num == 0 && exp.num < 0 {
                    return Err("zero to a negative power".to_string());
                }
                // Trivial bases stay exact even for exponents beyond i32.
                if base.num == base.den {
                    return Ok(CalcValue::from_i128(1)); // 1^n
                }
                if base.num == -base.den {
                    return Ok(CalcValue::from_i128(if exp.num % 2 == 0 { 1 } else { -1 }));
                }
                if base.num == 0 {
                    return Ok(CalcValue::from_i128(if exp.num == 0 { 1 } else { 0 }));
                }
                if let Ok(e) = i32::try_from(exp.num) {
                    if let Some(r) = base.checked_pow(e) {
                        return Ok(CalcValue::exact(r));
                    }
                    // Overflow: fall through to the f64 value.
                }
            }
        }
        if self.value == 0.0 && o.value < 0.0 {
            return Err("zero to a negative power".to_string());
        }
        if self.value < 0.0 && o.value.fract() != 0.0 {
            return Err("domain error".to_string());
        }
        let v = self.value.powf(o.value);
        if v.is_nan() {
            return Err("domain error".to_string());
        }
        if !v.is_finite() {
            return Err("result is not finite".to_string());
        }
        Ok(CalcValue::approx(v))
    }

    /// JS `%`: remainder with the sign of the dividend. Exact when both
    /// operands are exact and the computation fits `i128`.
    fn rem(self, o: Self) -> Result<Self, String> {
        if o.value == 0.0 {
            return Err("modulo by zero".to_string());
        }
        if let (Some(a), Some(b)) = (self.exact, o.exact) {
            if a.is_integer() && b.is_integer() {
                // b.num != 0 because o.value != 0 and b is exact.
                // i128::MIN % -1 == 0 mathematically; checked_rem says None.
                let r = if b.num == -1 { 0 } else { a.num % b.num };
                return Ok(CalcValue::from_i128(r));
            }
            if let Some(q) = a.checked_div(b) {
                // trunc toward zero
                let t = q.num / q.den;
                if let Some(back) = Rational::from_i128(t).checked_mul(b) {
                    if let Some(r) = a.checked_sub(back) {
                        return Ok(CalcValue::exact(r));
                    }
                }
            }
        }
        let v = self.value % o.value;
        if !v.is_finite() {
            return Err("result is not finite".to_string());
        }
        Ok(CalcValue::approx(v))
    }

    fn exact_int(&self) -> Option<i128> {
        match self.exact {
            Some(r) if r.is_integer() => Some(r.num),
            _ => None,
        }
    }

    /// Integer value under JS rules: exact inputs must be exact integers;
    /// approximate inputs may use the JS `1e-9` tolerance.
    fn as_int(&self, what: &str) -> Result<i128, String> {
        if let Some(r) = self.exact {
            if r.is_integer() {
                return Ok(r.num);
            }
            return Err(format!("{} needs integers", what));
        }
        let v = self.value;
        if v.is_finite() && (v - v.round()).abs() < 1e-9 {
            // i128::MAX as f64 rounds up to 2^127, hence strict bounds.
            if v > -1.7014118346046923e38 && v < 1.7014118346046923e38 {
                return Ok(v.round() as i128);
            }
            return Err(format!("{} domain error", what));
        }
        Err(format!("{} needs integers", what))
    }
}

/// Lanczos approximation of the gamma function, coefficients and
/// reflection exactly as in the JS engine.
fn gamma(z: f64) -> f64 {
    const P: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    if z < 0.5 {
        return std::f64::consts::PI / ((std::f64::consts::PI * z).sin() * gamma(1.0 - z));
    }
    let z = z - 1.0;
    let mut x = P[0];
    for i in 1..9 {
        x += P[i] / (z + i as f64);
    }
    let t = z + 7.5;
    (2.0 * std::f64::consts::PI).sqrt() * t.powf(z + 0.5) * (-t).exp() * x
}

/// log|gamma(z)| for z >= 1, same Lanczos coefficients. Used only to
/// approximate ncr/npr whose exact value overflowed i128 and whose JS
/// loop would need an impractical number of iterations.
fn ln_gamma(z: f64) -> f64 {
    const P: [f64; 9] = [
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    ];
    let z = z - 1.0;
    let mut x = P[0];
    for i in 1..9 {
        x += P[i] / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

fn factorial(v: CalcValue) -> Result<CalcValue, String> {
    if v.value < 0.0 {
        return Err("factorial of negative".to_string());
    }
    if v.value > 170.0 {
        return Err("factorial overflow".to_string());
    }
    if let Some(n) = v.exact_int() {
        // 33! is the largest factorial fitting i128; 34! overflows it.
        if n <= 33 {
            let mut r: i128 = 1;
            let mut i: i128 = 2;
            while i <= n {
                r *= i;
                i += 1;
            }
            return Ok(CalcValue::from_i128(r));
        }
        let mut r = 1.0f64;
        let mut i = 2.0f64;
        while i <= n as f64 {
            r *= i;
            i += 1.0;
        }
        return Ok(CalcValue::approx(r));
    }
    if v.exact.is_none() && (v.value - v.value.round()).abs() < 1e-12 {
        // JS: near-integer approximate input rounds to the integer loop.
        let n = v.value.round();
        let mut r = 1.0f64;
        let mut i = 2.0f64;
        while i <= n {
            r *= i;
            i += 1.0;
        }
        return Ok(CalcValue::approx(r));
    }
    let r = gamma(v.value + 1.0);
    if !r.is_finite() {
        return Err("result is not finite".to_string());
    }
    Ok(CalcValue::approx(r))
}

/// Exact binomial via u128 with per-step gcd reduction; `None` on
/// overflow beyond u128 (the caller then falls back to f64).
fn ncr_exact_u128(n: i128, k: i128) -> Option<u128> {
    let k = k.min(n - k);
    let mut r: u128 = 1;
    let mut i: i128 = 1;
    while i <= k {
        let mut term = (n - k + i) as u128;
        let iu = i as u128;
        let g1 = gcd_u128(r, iu);
        r /= g1;
        let mut d = iu / g1;
        let g2 = gcd_u128(term, d);
        term /= g2;
        d /= g2;
        debug_assert_eq!(d, 1);
        r = r.checked_mul(term)?;
        i += 1;
    }
    Some(r)
}

fn ncr(a: CalcValue, b: CalcValue) -> Result<CalcValue, String> {
    let n = a.as_int("ncr")?;
    let k = b.as_int("ncr")?;
    if k < 0 || k > n || n < 0 {
        return Err("ncr domain error".to_string());
    }
    let both_exact = a.is_exact() && b.is_exact();
    if let Some(r) = ncr_exact_u128(n, k) {
        if both_exact {
            if let Ok(ri) = i128::try_from(r) {
                return Ok(CalcValue::from_i128(ri));
            }
        }
        return Ok(CalcValue::approx(r as f64));
    }
    // Overflowed u128: JS f64 loop for modest k, log-gamma for huge k.
    let kk = k.min(n - k);
    let v = if kk <= 10_000 {
        let mut r = 1.0f64;
        let mut i = 1i128;
        while i <= kk {
            r = r * (n - kk + i) as f64 / i as f64;
            i += 1;
        }
        r.round()
    } else {
        (ln_gamma(n as f64 + 1.0) - ln_gamma(k as f64 + 1.0) - ln_gamma((n - k) as f64 + 1.0)).exp()
    };
    if !v.is_finite() {
        return Err("result is not finite".to_string());
    }
    Ok(CalcValue::approx(v))
}

fn npr(a: CalcValue, b: CalcValue) -> Result<CalcValue, String> {
    let n = a.as_int("npr")?;
    let k = b.as_int("npr")?;
    if k < 0 || k > n || n < 0 {
        return Err("npr domain error".to_string());
    }
    let both_exact = a.is_exact() && b.is_exact();
    let mut r: u128 = 1;
    let mut i: i128 = 0;
    let mut overflow = false;
    while i < k {
        match r.checked_mul((n - i) as u128) {
            Some(next) => r = next,
            None => {
                overflow = true;
                break;
            }
        }
        i += 1;
    }
    if !overflow {
        if both_exact {
            if let Ok(ri) = i128::try_from(r) {
                return Ok(CalcValue::from_i128(ri));
            }
        }
        return Ok(CalcValue::approx(r as f64));
    }
    let v = if k <= 10_000 {
        let mut r = 1.0f64;
        let mut i = 0i128;
        while i < k {
            r *= (n - i) as f64;
            i += 1;
        }
        r
    } else {
        (ln_gamma(n as f64 + 1.0) - ln_gamma((n - k) as f64 + 1.0)).exp()
    };
    if !v.is_finite() {
        return Err("result is not finite".to_string());
    }
    Ok(CalcValue::approx(v))
}

fn gcd_val(a: CalcValue, b: CalcValue) -> Result<CalcValue, String> {
    let x = a.as_int("gcd")?;
    let y = b.as_int("gcd")?;
    let g = gcd_u128(x.unsigned_abs(), y.unsigned_abs());
    if a.is_exact() && b.is_exact() {
        if let Ok(gi) = i128::try_from(g) {
            return Ok(CalcValue::from_i128(gi));
        }
    }
    Ok(CalcValue::approx(g as f64))
}

fn lcm_val(a: CalcValue, b: CalcValue) -> Result<CalcValue, String> {
    let x = a.as_int("lcm")?;
    let y = b.as_int("lcm")?;
    if x == 0 || y == 0 {
        return if a.is_exact() && b.is_exact() {
            Ok(CalcValue::from_i128(0))
        } else {
            Ok(CalcValue::approx(0.0))
        };
    }
    let g = gcd_u128(x.unsigned_abs(), y.unsigned_abs());
    if let Some(r) = (x.unsigned_abs() / g).checked_mul(y.unsigned_abs()) {
        if a.is_exact() && b.is_exact() {
            if let Ok(ri) = i128::try_from(r) {
                return Ok(CalcValue::from_i128(ri));
            }
        }
        return Ok(CalcValue::approx(r as f64));
    }
    let v = (x as f64).abs() * (y as f64).abs() / g as f64;
    if !v.is_finite() {
        return Err("result is not finite".to_string());
    }
    Ok(CalcValue::approx(v))
}

/// Integer square root of a u128 (floor).
fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros() + 1) / 2);
    loop {
        let y = (x + n / x) / 2;
        if y >= x {
            return x;
        }
        x = y;
    }
}

fn js_round(x: f64) -> f64 {
    let r = (x + 0.5).floor();
    if r == 0.0 {
        0.0
    } else {
        r
    }
}

fn apply_func(name: &str, args: &[CalcValue], degrees: bool) -> Result<CalcValue, String> {
    fn need(name: &str, args: &[CalcValue], n: usize) -> Result<(), String> {
        if args.len() != n {
            return Err(format!("{} needs {} argument(s)", name, n));
        }
        Ok(())
    }
    fn finite(v: f64) -> Result<CalcValue, String> {
        if v.is_nan() {
            return Err("domain error".to_string());
        }
        if !v.is_finite() {
            return Err("result is not finite".to_string());
        }
        Ok(CalcValue::approx(v))
    }
    let x = args[0];
    let trig = |f: fn(f64) -> f64| -> Result<CalcValue, String> {
        let rad = if degrees {
            x.value * std::f64::consts::PI / 180.0
        } else {
            x.value
        };
        finite(f(rad))
    };
    let inv_trig = |f: fn(f64) -> f64| -> Result<CalcValue, String> {
        let r = f(x.value);
        if r.is_nan() {
            return Err("domain error".to_string());
        }
        finite(if degrees {
            r * 180.0 / std::f64::consts::PI
        } else {
            r
        })
    };
    match name {
        "sin" => {
            need(name, args, 1)?;
            trig(f64::sin)
        }
        "cos" => {
            need(name, args, 1)?;
            trig(f64::cos)
        }
        "tan" => {
            need(name, args, 1)?;
            trig(f64::tan)
        }
        "asin" => {
            need(name, args, 1)?;
            if x.value < -1.0 || x.value > 1.0 {
                return Err("domain error".to_string());
            }
            inv_trig(f64::asin)
        }
        "acos" => {
            need(name, args, 1)?;
            if x.value < -1.0 || x.value > 1.0 {
                return Err("domain error".to_string());
            }
            inv_trig(f64::acos)
        }
        "atan" => {
            need(name, args, 1)?;
            inv_trig(f64::atan)
        }
        "sqrt" => {
            need(name, args, 1)?;
            if x.value < 0.0 {
                return Err("sqrt of negative".to_string());
            }
            if let Some(r) = x.exact {
                if r.num >= 0 {
                    let sn = isqrt_u128(r.num as u128);
                    let sd = isqrt_u128(r.den as u128);
                    if sn * sn == r.num as u128 && sd * sd == r.den as u128 {
                        if let (Ok(ni), Ok(di)) = (i128::try_from(sn), i128::try_from(sd)) {
                            if let Some(root) = Rational::new(ni, di) {
                                return Ok(CalcValue::exact(root));
                            }
                        }
                    }
                }
            }
            finite(x.value.sqrt())
        }
        "cbrt" => {
            need(name, args, 1)?;
            finite(x.value.cbrt())
        }
        "ln" => {
            need(name, args, 1)?;
            if x.value <= 0.0 {
                return Err("ln of non-positive".to_string());
            }
            finite(x.value.ln())
        }
        "log" => {
            need(name, args, 1)?;
            if x.value <= 0.0 {
                return Err("log of non-positive".to_string());
            }
            finite(x.value.log10())
        }
        "log2" => {
            need(name, args, 1)?;
            if x.value <= 0.0 {
                return Err("log2 of non-positive".to_string());
            }
            finite(x.value.log2())
        }
        "exp" => {
            need(name, args, 1)?;
            finite(x.value.exp())
        }
        "abs" => {
            need(name, args, 1)?;
            match x.exact {
                Some(r) => match Rational::new(r.num.checked_abs().unwrap_or(i128::MIN), r.den) {
                    // |i128::MIN / den| may not fit; fall back to f64 then.
                    Some(a) if r.num != i128::MIN => Ok(CalcValue::exact(a)),
                    _ => finite(x.value.abs()),
                },
                None => finite(x.value.abs()),
            }
        }
        "floor" => {
            need(name, args, 1)?;
            match x.exact {
                Some(r) => Ok(CalcValue::from_i128(r.floor_int())),
                None => finite(x.value.floor()),
            }
        }
        "ceil" => {
            need(name, args, 1)?;
            match x.exact {
                Some(r) => Ok(CalcValue::from_i128(r.ceil_int())),
                None => finite(x.value.ceil()),
            }
        }
        "round" => {
            need(name, args, 1)?;
            match x.exact {
                Some(r) => Ok(CalcValue::from_i128(r.round_int())),
                None => finite(js_round(x.value)),
            }
        }
        "ncr" => {
            need(name, args, 2)?;
            ncr(args[0], args[1])
        }
        "npr" => {
            need(name, args, 2)?;
            npr(args[0], args[1])
        }
        "gcd" => {
            need(name, args, 2)?;
            gcd_val(args[0], args[1])
        }
        "lcm" => {
            need(name, args, 2)?;
            lcm_val(args[0], args[1])
        }
        "gamma" => {
            need(name, args, 1)?;
            let pole = match x.exact {
                Some(r) => r.is_integer() && r.num <= 0,
                None => x.value <= 0.0 && (x.value - x.value.round()).abs() < 1e-12,
            };
            if pole {
                return Err("gamma pole".to_string());
            }
            finite(gamma(x.value))
        }
        _ => Err(format!("unknown function: {}", name)),
    }
}

const FUNCTIONS: [&str; 21] = [
    "sin", "cos", "tan", "asin", "acos", "atan", "sqrt", "cbrt", "ln", "log", "log2", "exp", "abs",
    "floor", "ceil", "round", "ncr", "npr", "gcd", "lcm", "gamma",
];

#[derive(Clone, Copy, Debug)]
enum Token {
    Num(CalcValue),
    Fn(&'static str),
    Op(char),
}

/// Parse a decimal literal exactly when it fits i128 rationals:
/// `0.1` is `1/10`, `1.5e2` is `150`. Falls back to f64 for literals
/// beyond i128 range/precision; errors if even f64 overflows.
fn parse_number_literal(text: &str) -> Result<CalcValue, String> {
    if let Some(v) = parse_number_exact(text) {
        return Ok(CalcValue::exact(v));
    }
    let v: f64 = text.parse().map_err(|_| "invalid number".to_string())?;
    if !v.is_finite() {
        return Err("number out of range".to_string());
    }
    Ok(CalcValue::approx(v))
}

fn parse_number_exact(text: &str) -> Option<Rational> {
    let (mantissa, exp10): (&str, i64) = match text.find(['e', 'E']) {
        Some(idx) => {
            let e: i64 = text[idx + 1..].parse().ok()?;
            (&text[..idx], e)
        }
        None => (text, 0),
    };
    let (int_part, frac_part) = match mantissa.find('.') {
        Some(idx) => (&mantissa[..idx], &mantissa[idx + 1..]),
        None => (mantissa, ""),
    };
    let mut digits = String::with_capacity(int_part.len() + frac_part.len());
    digits.push_str(int_part);
    digits.push_str(frac_part);
    // Strip leading zeros; an all-zero mantissa is exactly zero at any
    // scale (checked before scale arithmetic so an extreme exponent
    // on a zero mantissa cannot overflow).
    let digits = digits.trim_start_matches('0');
    if digits.is_empty() {
        return Some(Rational::from_i128(0));
    }
    // Checked scale arithmetic: exponents near i64::MIN/MAX (e.g.
    // `1.0e-9223372036854775808`) must fall back to f64, never panic
    // on overflow in debug builds or wrap in release builds.
    let mut scale: i64 = exp10.checked_sub(frac_part.len() as i64)?;
    // Strip trailing zeros into the scale so 1.000...0 stays exact.
    let trimmed = digits.trim_end_matches('0');
    scale = scale.checked_add((digits.len() - trimmed.len()) as i64)?;
    let mant: i128 = trimmed.parse().ok()?;
    if scale >= 0 {
        let pow = 10i128.checked_pow(u32::try_from(scale).ok()?)?;
        Rational::new(mant.checked_mul(pow)?, 1)
    } else {
        let pow = 10i128.checked_pow(u32::try_from(scale.checked_neg()?).ok()?)?;
        Rational::new(mant, pow)
    }
}

fn tokenize(src: &str) -> Result<Vec<Token>, String> {
    let chars: Vec<char> = src.chars().collect();
    let n = chars.len();
    let mut tokens: Vec<Token> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let c = chars[i];
        if c == ' ' || c == '\t' || c == '\n' || c == '\r' {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || (c == '.' && i + 1 < n && chars[i + 1].is_ascii_digit()) {
            let start = i;
            let mut dot = false;
            while i < n && (chars[i].is_ascii_digit() || (chars[i] == '.' && !dot)) {
                if chars[i] == '.' {
                    dot = true;
                }
                i += 1;
            }
            // Scientific notation only if digits actually follow, as in JS
            // (`2e` is 2 * e, not an invalid number).
            if i < n && (chars[i] == 'e' || chars[i] == 'E') {
                let mut k = i + 1;
                if k < n && (chars[k] == '+' || chars[k] == '-') {
                    k += 1;
                }
                if k < n && chars[k].is_ascii_digit() {
                    i = k;
                    while i < n && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            let text: String = chars[start..i].iter().collect();
            tokens.push(Token::Num(parse_number_literal(&text)?));
            if i < n && chars[i] == '.' {
                return Err("invalid number".to_string());
            }
            continue;
        }
        if c.is_ascii_alphabetic() {
            let start = i;
            while i < n && chars[i].is_ascii_alphabetic() {
                i += 1;
            }
            let word: String = chars[start..i]
                .iter()
                .collect::<String>()
                .to_ascii_lowercase();
            // The one digit-bearing function name. The JS tokenizer's
            // alpha-only scan made log2 unreachable; accept it here.
            if word == "log" && i < n && chars[i] == '2' {
                i += 1;
                tokens.push(Token::Fn("log2"));
                continue;
            }
            if let Some(f) = FUNCTIONS.iter().find(|f| **f == word) {
                tokens.push(Token::Fn(f));
            } else {
                let v = match word.as_str() {
                    "pi" => std::f64::consts::PI,
                    "e" => std::f64::consts::E,
                    "tau" => std::f64::consts::PI * 2.0,
                    "phi" => (1.0 + 5.0f64.sqrt()) / 2.0,
                    _ => return Err(format!("unknown identifier: {}", word)),
                };
                tokens.push(Token::Num(CalcValue::approx(v)));
            }
            continue;
        }
        match c {
            '+' | '-' | '*' | '/' | '%' | '^' | '!' | '(' | ')' | ',' => {
                tokens.push(Token::Op(c));
            }
            '×' => tokens.push(Token::Op('*')),
            '÷' => tokens.push(Token::Op('/')),
            '−' => tokens.push(Token::Op('-')),
            '√' => tokens.push(Token::Fn("sqrt")),
            'π' => tokens.push(Token::Num(CalcValue::approx(std::f64::consts::PI))),
            _ => return Err(format!("unexpected character: {}", c)),
        }
        i += 1;
    }
    // Implicit multiplication: 2pi, 2(3+4), (2)(3), 2sin(30), 3!2.
    let mut out: Vec<Token> = Vec::with_capacity(tokens.len());
    for idx in 0..tokens.len() {
        out.push(tokens[idx]);
        if let Some(b) = tokens.get(idx + 1) {
            let a_end = match tokens[idx] {
                Token::Num(_) => true,
                Token::Op(')') | Token::Op('!') => true,
                _ => false,
            };
            let b_start = match b {
                Token::Num(_) | Token::Fn(_) => true,
                Token::Op('(') => true,
                _ => false,
            };
            if a_end && b_start {
                out.push(Token::Op('*'));
            }
        }
    }
    Ok(out)
}

const MAX_DEPTH: usize = 128;

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    degrees: bool,
    depth: usize,
}

impl Parser {
    fn peek(&self) -> Option<Token> {
        self.tokens.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<Token> {
        let t = self.peek();
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn peek_op(&self, v: char) -> bool {
        matches!(self.peek(), Some(Token::Op(c)) if c == v)
    }

    fn expect_op(&mut self, v: char) -> Result<(), String> {
        match self.next() {
            Some(Token::Op(c)) if c == v => Ok(()),
            _ => Err(format!("expected \"{}\"", v)),
        }
    }

    fn expression(&mut self) -> Result<CalcValue, String> {
        let mut v = self.term()?;
        while self.peek_op('+') || self.peek_op('-') {
            let op = match self.next() {
                Some(Token::Op(c)) => c,
                _ => unreachable!(),
            };
            let r = self.term()?;
            v = if op == '+' { v.add(r) } else { v.sub(r) };
        }
        Ok(v)
    }

    fn term(&mut self) -> Result<CalcValue, String> {
        let mut v = self.unary()?;
        while self.peek_op('*') || self.peek_op('/') || self.peek_op('%') {
            let op = match self.next() {
                Some(Token::Op(c)) => c,
                _ => unreachable!(),
            };
            let r = self.unary()?;
            v = match op {
                '*' => v.mul(r),
                '/' => v.div(r)?,
                _ => v.rem(r)?,
            };
        }
        Ok(v)
    }

    fn unary(&mut self) -> Result<CalcValue, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err("expression too deeply nested".to_string());
        }
        let result = if self.peek_op('+') || self.peek_op('-') {
            let op = match self.next() {
                Some(Token::Op(c)) => c,
                _ => unreachable!(),
            };
            let v = self.unary()?;
            Ok(if op == '-' { v.neg() } else { v })
        } else {
            self.power()
        };
        self.depth -= 1;
        result
    }

    /// Power binds tighter than unary minus and is right-associative;
    /// the exponent may itself be signed (`2^-3`, `2^3^2 = 2^(3^2)`).
    fn power(&mut self) -> Result<CalcValue, String> {
        let v = self.postfix()?;
        if self.peek_op('^') {
            self.next();
            let exp = self.unary()?;
            return v.pow(exp);
        }
        Ok(v)
    }

    fn postfix(&mut self) -> Result<CalcValue, String> {
        let mut v = self.primary()?;
        while self.peek_op('!') {
            self.next();
            v = factorial(v)?;
        }
        Ok(v)
    }

    fn primary(&mut self) -> Result<CalcValue, String> {
        match self.next() {
            None => Err("unexpected end of expression".to_string()),
            Some(Token::Num(v)) => Ok(v),
            Some(Token::Fn(name)) => {
                self.expect_op('(')?;
                let mut args = vec![self.expression()?];
                while self.peek_op(',') {
                    self.next();
                    args.push(self.expression()?);
                }
                self.expect_op(')')?;
                apply_func(name, &args, self.degrees)
            }
            Some(Token::Op('(')) => {
                let v = self.expression()?;
                self.expect_op(')')?;
                Ok(v)
            }
            Some(_) => Err("unexpected token".to_string()),
        }
    }
}

/// Evaluate with an explicit angle mode (`degrees == true` is the JS
/// default). Exact results carry their rational form; see module docs.
pub fn eval_expression_angles(expr: &str, degrees: bool) -> Result<CalcValue, String> {
    if expr.trim().is_empty() {
        return Err("empty expression".to_string());
    }
    let tokens = tokenize(expr)?;
    let mut parser = Parser {
        tokens,
        pos: 0,
        degrees,
        depth: 0,
    };
    let v = parser.expression()?;
    if parser.pos < parser.tokens.len() {
        return Err("unexpected trailing input".to_string());
    }
    if !v.value.is_finite() {
        return Err("result is not finite".to_string());
    }
    Ok(v)
}

/// Evaluate an expression with degree trig, like the JS default.
pub fn eval_expression(expr: &str) -> Result<CalcValue, String> {
    eval_expression_angles(expr, true)
}

/// JS `Number.prototype.toString` for a finite nonzero f64, rebuilt from
/// Rust's shortest-round-trip exponential form.
fn js_number_to_string(v: f64) -> String {
    debug_assert!(v.is_finite() && v != 0.0);
    let sign = if v < 0.0 { "-" } else { "" };
    let s = format!("{:e}", v.abs()); // e.g. "1.2345e14", "5e-10"
    let (mantissa, exp_str) = s.split_once('e').unwrap();
    let exp10: i32 = exp_str.parse().unwrap();
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let digits = digits.trim_end_matches('0');
    let digits = if digits.is_empty() { "0" } else { digits };
    let k = digits.len() as i32;
    let n = exp10 + 1; // value = digits * 10^(n-k)
    if k <= n && n <= 21 {
        format!("{}{}{}", sign, digits, "0".repeat((n - k) as usize))
    } else if 0 < n && n <= 21 {
        format!(
            "{}{}.{}",
            sign,
            &digits[..n as usize],
            &digits[n as usize..]
        )
    } else if -6 < n && n <= 0 {
        format!("{}0.{}{}", sign, "0".repeat((-n) as usize), digits)
    } else {
        let e = n - 1;
        let e_str = if e >= 0 {
            format!("e+{}", e)
        } else {
            format!("e{}", e)
        };
        if k == 1 {
            format!("{}{}{}", sign, digits, e_str)
        } else {
            format!("{}{}.{}{}", sign, &digits[..1], &digits[1..], e_str)
        }
    }
}

/// The JS `formatResult`: exponential (8 decimal places, trailing zeros
/// trimmed) outside `[1e-9, 1e15)`, otherwise 12 significant digits with
/// JS number-to-string rendering. Non-finite input renders as
/// `NaN`/`Infinity`/`-Infinity` where the JS throws (see module docs).
pub fn format_f64_result(v: f64) -> String {
    if v.is_nan() {
        return "NaN".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    if v == 0.0 {
        return "0".to_string(); // also normalises -0, as in JS
    }
    if v.abs() >= 1e15 || v.abs() < 1e-9 {
        let s = format!("{:.8e}", v); // e.g. "1.23456789e21", "5.00000000e-10"
        let (mantissa, exp_str) = s.split_once('e').unwrap();
        let exp: i32 = exp_str.parse().unwrap();
        let mantissa = mantissa.trim_end_matches('0').trim_end_matches('.');
        if exp >= 0 {
            format!("{}e+{}", mantissa, exp)
        } else {
            format!("{}e{}", mantissa, exp)
        }
    } else {
        // JS: String(parseFloat(v.toPrecision(12)))
        let rounded: f64 = format!("{:.11e}", v).parse().unwrap();
        if rounded == 0.0 {
            return "0".to_string();
        }
        js_number_to_string(rounded)
    }
}

/// Display form: exact integers print in full; exact fractions and
/// approximations print via the JS `formatResult` decimal rules.
pub fn format_calc_value(v: &CalcValue) -> String {
    match v.exact {
        Some(r) if r.is_integer() => r.num.to_string(),
        _ => format_f64_result(v.value),
    }
}

/// Full display form: exact fractions show both forms (`3/4 = 0.75`),
/// exact integers print in full, approximations use JS `formatResult`.
/// The decimal side is joined with `≈`, not `=`, whenever it is not
/// exactly the rational value: non-terminating decimals (`1/3`) and
/// terminating decimals the 12-significant-digit rendering rounds
/// (`1/1048576`) must not claim exact equality with a rounded decimal.
pub fn format_calc_value_full(v: &CalcValue) -> String {
    match v.exact {
        Some(r) if r.is_integer() => r.num.to_string(),
        Some(r) => {
            let decimal = format_f64_result(v.value);
            let exact_decimal = parse_number_exact(&decimal) == Some(r);
            let joiner = if exact_decimal { "=" } else { "≈" };
            format!("{}/{} {} {}", r.num, r.den, joiner, decimal)
        }
        None => format_f64_result(v.value),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(expr: &str) -> CalcValue {
        eval_expression(expr).unwrap_or_else(|e| panic!("{}: {}", expr, e))
    }

    fn ev_rad(expr: &str) -> CalcValue {
        eval_expression_angles(expr, false).unwrap_or_else(|e| panic!("{}: {}", expr, e))
    }

    fn assert_exact(expr: &str, num: i128, den: i128) {
        let v = ev(expr);
        assert_eq!(
            v.exact,
            Rational::new(num, den),
            "{} should be exactly {}/{}",
            expr,
            num,
            den
        );
    }

    fn assert_approx(expr: &str, expected: f64) {
        let v = ev(expr);
        assert!(
            (v.value - expected).abs() < 1e-12,
            "{} = {} (expected {})",
            expr,
            v.value,
            expected
        );
    }

    #[test]
    fn precedence_and_associativity() {
        assert_exact("2+3*4", 14, 1);
        assert_exact("(2+3)*4", 20, 1);
        assert_exact("10-4-3", 3, 1);
        assert_exact("100/10/2", 5, 1);
        assert_exact("2^3^2", 512, 1); // right-associative
        assert_exact("-3^2", -9, 1); // power binds tighter than unary minus
        assert_exact("(-3)^2", 9, 1);
        assert_exact("2^-2", 1, 4);
        assert_exact("--5", 5, 1);
        assert_exact("3*-2", -6, 1);
    }

    #[test]
    fn exact_decimal_literals() {
        assert_exact("0.1", 1, 10);
        assert_exact("0.1+0.2", 3, 10);
        assert_exact(".5+.25", 3, 4);
        assert_exact("1.5e2", 150, 1);
        assert_exact("1e-3", 1, 1000);
        assert_exact("2.50", 5, 2);
        assert_exact("0.000", 0, 1);
        assert_exact("5.", 5, 1);
    }

    #[test]
    fn exact_rational_arithmetic() {
        assert_exact("1/3+1/6", 1, 2);
        assert_exact("2/3*9/4", 3, 2);
        assert_exact("(1/2)/(3/4)", 2, 3);
        assert_exact("1/3*3", 1, 1);
        assert_exact("10^20", 100_000_000_000_000_000_000, 1);
        assert_exact("(2/3)^-2", 9, 4);
        assert_exact("0^0", 1, 1);
        assert_exact("(-2)^3", -8, 1);
    }

    #[test]
    fn implicit_multiplication() {
        assert_exact("2(3+4)", 14, 1);
        assert_exact("(2)(3)", 6, 1);
        assert_exact("3!2", 12, 1);
        assert_exact("2 3", 6, 1);
        assert_approx("2pi", 2.0 * std::f64::consts::PI);
        assert_approx("2sin(30)", 1.0);
        assert_approx("3√(4)", 6.0);
    }

    #[test]
    fn constants_are_approx() {
        assert_approx("pi", std::f64::consts::PI);
        assert_approx("e", std::f64::consts::E);
        assert_approx("tau", 2.0 * std::f64::consts::PI);
        assert_approx("phi", (1.0 + 5.0f64.sqrt()) / 2.0);
        assert!(!ev("pi").is_exact());
        assert_approx("PI", std::f64::consts::PI); // case-insensitive, as JS
    }

    #[test]
    fn trig_degrees_default() {
        assert_approx("sin(30)", 0.5);
        assert_approx("cos(60)", 0.5);
        assert_approx("tan(45)", 1.0);
        assert_approx("asin(1)", 90.0);
        assert_approx("acos(0)", 90.0);
        assert_approx("atan(1)", 45.0);
    }

    #[test]
    fn trig_radians_mode() {
        assert!((ev_rad("sin(pi/2)").value - 1.0).abs() < 1e-12);
        assert!((ev_rad("asin(1)").value - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        assert!((ev_rad("cos(0)").value - 1.0).abs() < 1e-12);
        // Same expression, degrees mode, is a different (small) angle.
        assert!(ev("sin(pi/2)").value < 0.03);
    }

    #[test]
    fn sqrt_exact_and_approx() {
        assert_exact("sqrt(9)", 3, 1);
        assert_exact("sqrt(4/9)", 2, 3);
        assert_exact("sqrt(0)", 0, 1);
        let v = ev("sqrt(2)");
        assert!(!v.is_exact());
        assert!((v.value - 2.0f64.sqrt()).abs() < 1e-15);
        assert!(eval_expression("sqrt(-1)").is_err());
    }

    #[test]
    fn logs_exp_cbrt() {
        assert_approx("log(1000)", 3.0);
        assert_approx("log2(8)", 3.0);
        assert_approx("ln(e)", 1.0);
        assert_approx("exp(0)", 1.0);
        assert_approx("cbrt(-27)", -3.0);
        assert_approx("cbrt(27)", 3.0);
        assert!(eval_expression("ln(0)").is_err());
        assert!(eval_expression("log(-5)").is_err());
        assert!(eval_expression("log2(0)").is_err());
    }

    #[test]
    fn abs_floor_ceil_round_exact() {
        assert_exact("abs(-1.5)", 3, 2);
        assert_exact("floor(-1.5)", -2, 1);
        assert_exact("floor(1.9)", 1, 1);
        assert_exact("ceil(-1.5)", -1, 1);
        assert_exact("ceil(1.1)", 2, 1);
        assert_exact("round(2.5)", 3, 1);
        assert_exact("round(-2.5)", -2, 1); // JS Math.round: half toward +inf
        assert_exact("round(2.4)", 2, 1);
    }

    #[test]
    fn factorial_exact_and_gamma() {
        assert_exact("0!", 1, 1);
        assert_exact("5!", 120, 1);
        assert_exact("3!!", 720, 1);
        assert_exact("-3!", -6, 1);
        assert_exact("2^3!", 64, 1);
        assert!(ev("33!").is_exact());
        assert!(!ev("34!").is_exact()); // beyond i128: f64 fallback
        assert_approx("0.5!", 0.886226925452758); // gamma(1.5) = sqrt(pi)/2
        assert!(eval_expression("(-1)!").is_err());
        assert!(eval_expression("171!").is_err());
    }

    #[test]
    fn gamma_function() {
        assert_approx("gamma(5)", 24.0);
        assert_approx("gamma(0.5)", std::f64::consts::PI.sqrt());
        assert_approx("gamma(-0.5)", -2.0 * std::f64::consts::PI.sqrt());
        assert!(!ev("gamma(5)").is_exact());
        assert!(eval_expression("gamma(0)").is_err());
        assert!(eval_expression("gamma(-2)").is_err());
    }

    #[test]
    fn combinatorics_exact() {
        assert_exact("ncr(10,3)", 120, 1);
        assert_exact("ncr(52,5)", 2598960, 1);
        assert_exact("ncr(5,0)", 1, 1);
        assert_exact("npr(10,3)", 720, 1);
        assert_exact("gcd(48,36)", 12, 1);
        assert_exact("gcd(0,5)", 5, 1);
        assert_exact("gcd(-48,36)", 12, 1);
        assert_exact("lcm(4,6)", 12, 1);
        assert_exact("lcm(0,5)", 0, 1);
    }

    #[test]
    fn combinatorics_errors_and_overflow() {
        assert!(eval_expression("ncr(5,7)").is_err());
        assert!(eval_expression("ncr(5.5,2)").is_err());
        assert!(eval_expression("npr(3,4)").is_err());
        assert!(eval_expression("gcd(1.5,2)").is_err());
        assert!(eval_expression("ncr(5)").is_err());
        assert!(eval_expression("ncr(5,2,1)").is_err());
        // Beyond i128: approximate, still finite and roughly right.
        let v = ev("ncr(200,100)");
        assert!(!v.is_exact());
        assert!((v.value / 9.05485146561e58 - 1.0).abs() < 1e-9);
    }

    #[test]
    fn modulo_js_semantics() {
        assert_exact("10%3", 1, 1);
        assert_exact("-10%3", -1, 1); // sign of dividend, as JS
        assert_exact("10%-3", 1, 1);
        assert_exact("5.5%2", 3, 2);
        assert!(eval_expression("10%0").is_err());
        assert!(eval_expression("50%").is_err()); // no percent postfix in JS
    }

    #[test]
    fn unicode_operators() {
        assert_exact("3×4÷2", 6, 1);
        assert_exact("5−8", -3, 1);
        assert_exact("√(16)", 4, 1);
        assert_approx("π", std::f64::consts::PI);
        assert_approx("2π", 2.0 * std::f64::consts::PI);
    }

    #[test]
    fn errors_fail_closed() {
        for expr in [
            "",
            "   ",
            "1/0",
            "0/0",
            "foo",
            "foo(1)",
            "2+",
            "(2+3",
            "2+3)",
            "2..3",
            "asin(2)",
            "acos(-2)",
            "2^^3",
            "sin()",
            "sin(1,2)",
            "2&3",
            "0^-1",
            "(-2)^0.5",
            "exp(1000)",
            "1e400",
            "sqrt 4",     // functions require parentheses, as JS
            "log10(100)", // not a JS function; log is base 10
        ] {
            assert!(eval_expression(expr).is_err(), "{} should error", expr);
        }
    }

    #[test]
    fn trailing_garbage_rejected() {
        assert!(eval_expression("2+3 4)").is_err());
        assert!(eval_expression("2,3").is_err());
        assert!(eval_expression("(2))").is_err());
    }

    #[test]
    fn deep_nesting_errors_not_crashes() {
        let expr = format!("{}1{}", "(".repeat(600), ")".repeat(600));
        assert!(eval_expression(&expr).is_err());
        let ok = format!("{}1{}", "(".repeat(100), ")".repeat(100));
        assert_exact(&ok, 1, 1);
    }

    #[test]
    fn overflow_degrades_to_approx() {
        let v = ev("10^39");
        assert!(!v.is_exact());
        assert!((v.value / 1e39 - 1.0).abs() < 1e-12);
        let v = ev("10^38+10^38");
        assert!(!v.is_exact());
        assert!((v.value / 2e38 - 1.0).abs() < 1e-12);
        // Trivial bases stay exact at any exponent.
        assert_exact("1^999999999999", 1, 1);
        assert_exact("(-1)^999999999999", -1, 1);
    }

    #[test]
    fn approx_inputs_use_js_tolerance() {
        // exp(0) is approximate 1; gcd accepts it under the JS 1e-9 rule,
        // but the result is not claimed exact.
        let v = ev("gcd(exp(0)*6,4)");
        assert!(!v.is_exact());
        assert!((v.value - 2.0).abs() < 1e-12);
    }

    #[test]
    fn rational_basics() {
        assert_eq!(Rational::new(6, -8), Some(Rational { num: -3, den: 4 }));
        assert_eq!(Rational::new(-6, -8), Some(Rational { num: 3, den: 4 }));
        assert_eq!(Rational::new(0, -5), Some(Rational { num: 0, den: 1 }));
        assert_eq!(Rational::new(1, 0), None);
        assert_eq!(Rational::new(i128::MIN, -1), None); // 2^127 does not fit
        assert!(Rational::from_i128(3).is_integer());
        assert!(!Rational::new(3, 2).unwrap().is_integer());
        assert_eq!(Rational::new(1, 4).unwrap().to_f64(), 0.25);
    }

    #[test]
    fn rational_checked_ops() {
        let half = Rational::new(1, 2).unwrap();
        let third = Rational::new(1, 3).unwrap();
        assert_eq!(half.checked_add(third), Rational::new(5, 6));
        assert_eq!(half.checked_sub(third), Rational::new(1, 6));
        assert_eq!(half.checked_mul(third), Rational::new(1, 6));
        assert_eq!(half.checked_div(third), Rational::new(3, 2));
        assert_eq!(half.checked_div(Rational::from_i128(0)), None);
        assert_eq!(half.checked_neg(), Rational::new(-1, 2));
        assert_eq!(half.checked_pow(-2), Rational::new(4, 1));
        assert_eq!(half.checked_pow(0), Rational::new(1, 1));
        assert_eq!(
            Rational::from_i128(i128::MAX).checked_add(Rational::from_i128(1)),
            None
        );
        assert_eq!(Rational::from_i128(i128::MIN).checked_neg(), None);
        assert_eq!(Rational::from_i128(0).checked_pow(-1), None);
        // Cross-cancellation keeps this representable.
        let big = Rational::new(i128::MAX, 3).unwrap();
        assert_eq!(
            big.checked_mul(Rational::new(3, i128::MAX).unwrap()),
            Rational::new(1, 1)
        );
    }

    #[test]
    fn calc_value_api() {
        let a = CalcValue::from_i128(3);
        let b = CalcValue::exact(Rational::new(1, 2).unwrap());
        assert!(a.is_exact() && b.is_exact());
        assert_eq!(a.add(b).exact, Rational::new(7, 2));
        assert_eq!(a.sub(b).exact, Rational::new(5, 2));
        assert_eq!(a.mul(b).exact, Rational::new(3, 2));
        assert_eq!(a.div(b).unwrap().exact, Rational::new(6, 1));
        assert_eq!(a.neg().exact, Rational::new(-3, 1));
        assert_eq!(a.pow(b).unwrap().exact, None); // sqrt(3): approximate
        assert!(a.div(CalcValue::from_i128(0)).is_err());
        let approx = CalcValue::approx(0.1).add(CalcValue::approx(0.2));
        assert!(!approx.is_exact());
    }

    #[test]
    fn format_f64_js_rules() {
        assert_eq!(format_f64_result(0.0), "0");
        assert_eq!(format_f64_result(-0.0), "0");
        assert_eq!(format_f64_result(0.1 + 0.2), "0.3");
        assert_eq!(format_f64_result(1.0 / 3.0), "0.333333333333");
        assert_eq!(format_f64_result(2.0 / 3.0), "0.666666666667");
        assert_eq!(format_f64_result(123456789012345.0), "123456789012000");
        assert_eq!(format_f64_result(999999999999999.0), "1000000000000000");
        assert_eq!(format_f64_result(1e15), "1e+15");
        assert_eq!(format_f64_result(1.5e15), "1.5e+15");
        assert_eq!(format_f64_result(123456789012345678.0), "1.23456789e+17");
        assert_eq!(format_f64_result(1e-9), "1e-9");
        assert_eq!(format_f64_result(1.5e-7), "1.5e-7");
        assert_eq!(format_f64_result(1.5e-6), "0.0000015");
        assert_eq!(format_f64_result(5e-10), "5e-10");
        assert_eq!(format_f64_result(-2.5), "-2.5");
        assert_eq!(format_f64_result(f64::NAN), "NaN");
        assert_eq!(format_f64_result(f64::INFINITY), "Infinity");
    }

    #[test]
    fn format_calc_values() {
        assert_eq!(format_calc_value(&ev("42")), "42");
        assert_eq!(format_calc_value(&ev("10^20")), "100000000000000000000");
        assert_eq!(format_calc_value(&ev("1/3")), "0.333333333333");
        assert_eq!(format_calc_value(&ev("pi")), "3.14159265359");
        assert_eq!(format_calc_value_full(&ev("3/4")), "3/4 = 0.75");
        assert_eq!(format_calc_value_full(&ev("-3/4")), "-3/4 = -0.75");
        assert_eq!(format_calc_value_full(&ev("0.1+0.2")), "3/10 = 0.3");
        assert_eq!(format_calc_value_full(&ev("42")), "42");
        assert_eq!(format_calc_value_full(&ev("pi")), "3.14159265359");
        // Non-terminating decimal: approximate joiner, never `=`.
        assert_eq!(format_calc_value_full(&ev("1/3")), "1/3 ≈ 0.333333333333");
        assert_eq!(format_calc_value_full(&ev("1/6")), "1/6 ≈ 0.166666666667");
        assert_eq!(format_calc_value_full(&ev("-2/3")), "-2/3 ≈ -0.666666666667");
        // Terminating but rounded by the 12-digit rendering: also `≈`.
        assert_eq!(
            format_calc_value_full(&ev("1/1048576")),
            "1/1048576 ≈ 9.53674316406e-7"
        );
        // Terminating and rendered exactly: `=` stays.
        assert_eq!(format_calc_value_full(&ev("1/8")), "1/8 = 0.125");
    }

    #[test]
    fn extreme_exponents_do_not_overflow() {
        // Scale arithmetic near i64::MIN/MAX must not panic; the
        // literal falls back to f64 (underflow to 0 / range error).
        assert_eq!(ev("1.0e-9223372036854775808").value, 0.0);
        assert_eq!(ev("0e-9223372036854775808").value, 0.0);
        assert_eq!(ev("0.0e9223372036854775807").value, 0.0);
        assert!(eval_expression("1e9223372036854775807").is_err());
        assert!(eval_expression("1000e9223372036854775807").is_err());
        assert_eq!(parse_number_exact("1.0e-9223372036854775808"), None);
    }

    #[test]
    fn mixed_exact_approx_promotes() {
        // Exact operand combined with an approximate one stays approximate.
        let v = ev("1/3+pi");
        assert!(!v.is_exact());
        let v = ev("sqrt(2)*sqrt(2)");
        assert!(!v.is_exact());
        assert!((v.value - 2.0).abs() < 1e-12);
        // But exact subexpressions still ground their part.
        assert_exact("(0.1+0.2)*10", 3, 1);
    }

    #[test]
    fn scientific_notation_edges() {
        assert_exact("2e3", 2000, 1);
        assert_approx("2e", 2.0 * std::f64::consts::E); // JS: 2 * e
        assert_exact("1E2", 100, 1);
        assert_exact("1.5e-2", 3, 200);
    }
}
