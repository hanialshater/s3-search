/// `json.dumps(x)` for any float64, byte for byte (S3B2, kind 3): Python's `float.__repr__`, the shortest round-trip
/// digits (ryu's, the same digits as CPython's dtoa shortest mode) laid out by CPython's 'r' rule: positional when the
/// decimal point position decpt (x = 0.d1d2... x 10^decpt) has -4 < decpt <= 16, else d[.ddd]e+XX / e-XX (at least
/// two exponent digits); and NaN, Infinity, -Infinity as json.dumps writes them.
pub fn push_pyrepr(out: &mut Vec<u8>, x: f64, buf: &mut ryu::Buffer) {
    // The common case first (plat-m26: render 0.66 against 0.30 ms on kind 1): in repr's positional range ryu's text is
    // already Python's (kind 1's whole premise, held by tests/float_vectors.txt), so no layout work and no allocation.
    let m = x.abs();
    if x.is_finite() && x != 0.0 && m >= 1e-4 && m < 1e16 {
        out.extend_from_slice(buf.format_finite(x).as_bytes());
        return;
    }
    if x.is_nan() {
        out.extend_from_slice(b"NaN");
        return;
    }
    if x.is_infinite() {
        out.extend_from_slice(if x > 0.0 { b"Infinity" } else { b"-Infinity" });
        return;
    }
    if x == 0.0 {
        out.extend_from_slice(if x.is_sign_negative() { b"-0.0" } else { b"0.0" });
        return;
    }
    let s = buf.format_finite(x.abs());
    let (mant, exp) = match s.find('e') {
        Some(p) => (&s[..p], s[p + 1..].parse::<i32>().unwrap_or(0)),
        None => (s, 0),
    };
    let (ip, fp) = match mant.find('.') {
        Some(p) => (&mant[..p], &mant[p + 1..]),
        None => (mant, ""),
    };
    let n = ip.len() + fp.len();
    let mut dbuf = [0u8; 64];                                  // no allocation on the slow path (ryu's text is short)
    let heap: Vec<u8>;
    let digits: &[u8] = if n <= dbuf.len() {
        dbuf[..ip.len()].copy_from_slice(ip.as_bytes());
        dbuf[ip.len()..n].copy_from_slice(fp.as_bytes());
        &dbuf[..n]
    } else {
        heap = [ip.as_bytes(), fp.as_bytes()].concat();
        &heap
    };
    let z = digits.iter().take_while(|&&c| c == b'0').count();
    let decpt = ip.len() as i32 - z as i32 + exp;
    let mut d: &[u8] = &digits[z..];
    while d.len() > 1 && d[d.len() - 1] == b'0' {
        d = &d[..d.len() - 1];
    }
    if x < 0.0 {
        out.push(b'-');
    }
    if decpt > -4 && decpt <= 16 {
        if decpt <= 0 {
            out.extend_from_slice(b"0.");
            for _ in 0..(-decpt) {
                out.push(b'0');
            }
            out.extend_from_slice(d);
        } else if decpt as usize >= d.len() {
            out.extend_from_slice(d);
            for _ in 0..(decpt as usize - d.len()) {
                out.push(b'0');
            }
            out.extend_from_slice(b".0");
        } else {
            out.extend_from_slice(&d[..decpt as usize]);
            out.push(b'.');
            out.extend_from_slice(&d[decpt as usize..]);
        }
    } else {
        out.push(d[0]);
        if d.len() > 1 {
            out.push(b'.');
            out.extend_from_slice(&d[1..]);
        }
        let e = decpt - 1;
        out.push(b'e');
        out.push(if e < 0 { b'-' } else { b'+' });
        let ea = e.unsigned_abs();
        if ea < 10 {
            out.push(b'0');
        }
        out.extend_from_slice(ea.to_string().as_bytes());
    }
}
