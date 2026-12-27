//! A tail call is listed at the instruction that leaves the function, which needn't be its last one.

use craft_anything_disasm::{Image, Limits, NoControl, Program};
use craft_anything_formats::{Arch, Symbol, SymbolKind};

#[test]
fn a_tail_call_is_listed_where_it_leaves() {
    // The first function jumps to the second in its middle, branches to the third, and last runs into the second.
    let x64 = [
        &[0x85, 0xff, 0x74, 0x05][..],            // 1000 test edi, edi; je 1009
        &[0xe9, 0x0a, 0, 0, 0],                   // 1004 jmp 1013
        &[0x85, 0xf6, 0x0f, 0x84, 0x03, 0, 0, 0], // 1009 test esi, esi; 100b je 1014
        &[0x31, 0xc0, 0xc3, 0xc3],                // 1011 xor eax, eax; 1013 ret; 1014 ret
    ]
    .concat();
    // 1000 cbz w0, 1008; b 1010; 1008 cbz w1, 1014; mov w0, #0; 1010 ret; 1014 ret
    let arm64 = [0x3400_0040u32, 0x1400_0003, 0x3400_0061, 0x5280_0000, 0xd65f_03c0, 0xd65f_03c0].map(u32::to_le_bytes).concat();
    for (arch, code, [second, third], [jump, branch, last]) in
        [(Arch::X86_64, x64, [0x1013, 0x1014], [0x1004, 0x100b, 0x1011]), (Arch::Aarch64, arm64, [0x1010, 0x1014], [0x1004, 0x1008, 0x100c])]
    {
        let mut image = Image::raw(code.into(), arch, 0x1000);
        for addr in [0x1000, second, third] {
            image.bin.symbols.push(Symbol {
                name: format!("at_{addr:x}"),
                demangled: None,
                addr,
                size: 0,
                kind: SymbolKind::Function,
                global: true,
                weak: false,
                defined: true,
                dynamic: false,
            });
        }
        let program = Program::analyze(&image, &Limits::default(), &NoControl).unwrap();
        let mut listed: Vec<_> = program.callees(&program.functions[&0x1000]).iter().map(|c| (c.site, c.target.unwrap())).collect();
        listed.sort_unstable();
        assert_eq!(listed, [(jump, second), (branch, third), (last, second)], "{arch:?}");
        // The other direction says the same about the two that are branches.
        assert_eq!(program.callers(second), [(jump, Some(0x1000))], "{arch:?}");
        assert_eq!(program.callers(third), [(branch, Some(0x1000))], "{arch:?}");
    }
}
