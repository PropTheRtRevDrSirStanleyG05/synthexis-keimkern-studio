use craft_anything_formats::swift_demangle::{Status, demangle};

fn dm(symbol: &str) -> String {
    let d = demangle(symbol);
    assert_eq!(d.status, Status::Demangled, "{symbol}: {:?}", d.reason);
    d.demangled.unwrap_or_default()
}

#[test]
fn punycode_identifiers() {
    assert_eq!(
        dm("_$s10Foundation6LocaleV12LanguageCodeV0018norwegianBokml_xibAEvpZMV"),
        "property descriptor for static Foundation.Locale.LanguageCode.norwegianBokmål : Foundation.Locale.LanguageCode"
    );
    assert_eq!(
        dm("_$s10Foundation6LocaleV6RegionV0014cteDIvoire_rbbAEvpZMV"),
        "property descriptor for static Foundation.Locale.Region.côteDIvoire : Foundation.Locale.Region"
    );
    assert_eq!(dm("_$s0012vergenza_JFa"), "vergüenza");
}

/// A name in backticks and a C++ template hold characters such as `(`, `<` and a space. From two
/// small libraries built with Apple Swift 6.4.4, expected text from `swift-demangle`.
#[test]
fn punctuation_in_an_identifier_is_read() {
    // The compiler writes a space between backticks as U+00A0.
    assert_eq!(dm("_$s3raw0025Shelfold_niaEHICGcoaDGdlaV0018toprow_rgaGGJCFbhaSivg"), "raw.`Shelf\u{a0}(old)`.`top\u{a0}row`.getter : Swift.Int");
    assert_eq!(
        dm("_$s3cxx6insideySdSo5depotO0042RackCIntdepotCrateCDouble_HuFIiijHbAxraDeaVF"),
        "cxx.inside(__C.depot.Rack<CInt, depot.Crate<CDouble>>) -> Swift.Double"
    );
    // Constructed: `a`, one code point and `b`. U+D87E stands for `~`. The first and the last of the
    // range are names of their own here. U+D800 would be a NUL, which no name holds, and nothing
    // from U+D880 up to U+DFFF is a character.
    assert_eq!(dm("$s4main007ab_soJkSivp"), "main.a~b : Swift.Int");
    assert_eq!(dm("$s4main004jbJbSivp"), "main.\u{1} : Swift.Int");
    assert_eq!(dm("$s4main004EeJbSivp"), "main.\u{7f} : Swift.Int");
    for s in ["$s4main007ab_zdJkSivp", "$s4main007ab_yoJkSivp", "$s4main007ab_geElSivp"] {
        assert_eq!(demangle(s).status, Status::Invalid, "{s}");
    }
}

#[test]
fn malformed_punycode_is_invalid() {
    for s in ["_$s00", "_$s000", "_$s000abc_", "_$s005x", "_$s0018JJJJJJJJJJJJJJJJJJ", "_$s009lAJACHBGa"] {
        assert_eq!(demangle(s).status, Status::Invalid, "{s}");
    }
}
