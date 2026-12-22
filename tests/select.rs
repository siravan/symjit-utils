//! symjit 2.31.2's MIR in the tools: `Select` (a select with its condition in a register), `Min` and
//! `Max`, bit for bit in objects (x86-64, AVX2, AVX-512, AArch64 under qemu) and in WebAssembly, with
//! every aliasing of their registers (hand-written MIR, as symjit's `tests/select.rs`); and
//! `Reg::Raw`, the machine registers of a funclet's arguments, which only the MIR that `promote`
//! lowers in compress mode holds: never a saved file, but the generators must take it.
//! The PTX backend's selects are in `tests/sjb2ptx.rs` (`arithmetic`).

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};
use symjit::backend::{Mir, MirInstruction, MirKind, Reg};
use symjit::{var, Application, Compiler, Complex, Composer, Config, Slot, Storage, Translator};
use symjit_utils::sjb::SavedModel;
use symjit_utils::ssa::{to_ssa, SsaModel};

/// (dst, cond, true_val, false_val): x, y, t, f and x < y are in Gen(0) to Gen(4)
const SELECTS: [[u8; 4]; 6] = [
    [0, 4, 2, 3],
    [4, 4, 2, 3],
    [2, 4, 2, 3],
    [3, 4, 2, 3],
    [0, 4, 2, 2],
    [4, 4, 2, 2],
];

/// (dst, s1, s2) of `Min` and `Max`
const PAIRS: [[u8; 3]; 7] = [
    [4, 0, 1],
    [0, 0, 1],
    [1, 0, 1],
    [4, 2, 3],
    [2, 2, 3],
    [3, 2, 3],
    [4, 2, 2],
];

/// an operation (its JSON), its destination and the register whose value it must give
struct Case {
    op: Value,
    dst: u8,
    want: Box<dyn Fn(&[f64; 4]) -> u8>,
}

fn cases() -> Vec<Case> {
    let g = |n: u8| json!({ "Gen": n });
    let mut cases = Vec::new();
    for [dst, c, t, f] in SELECTS {
        cases.push(Case {
            op: json!({"Select": {"dst": g(dst), "cond": g(c), "true_val": g(t), "false_val": g(f)}}),
            dst,
            want: Box::new(move |r| if r[0] < r[1] { t } else { f }),
        });
    }
    for max in [false, true] {
        for [dst, a, b] in PAIRS {
            let op = if max { "Max" } else { "Min" };
            cases.push(Case {
                op: json!({"Bi": {"op": op, "dst": g(dst), "s1": g(a), "s2": g(b)}}),
                dst,
                // x86's minsd and maxsd: the second operand for a NaN and for two zeros
                want: Box::new(move |r| {
                    let (x, y) = (r[a as usize], r[b as usize]);
                    if (max && x > y) || (!max && x < y) {
                        a
                    } else {
                        b
                    }
                }),
            });
        }
    }
    cases
}

/// rows of (x, y, t, f): x < y, x = y, x > y, NaN, with special values to select
fn rows() -> Vec<[f64; 4]> {
    let nan = f64::from_bits(0x7ff8_0000_0000_1234);
    let vals = [1.5, -0.0, 0.0, nan, f64::NEG_INFINITY, 5e-324, -7.25];
    let conds = [
        (1.0, 2.0),
        (2.0, 2.0),
        (3.0, 2.0),
        (f64::NAN, 2.0),
        (2.0, f64::NAN),
        (-0.0, 0.0),
    ];
    (0..88)
        .map(|i| {
            let (x, y) = conds[(i * 5 + i / 6) % conds.len()];
            [x, y, vals[i % 7], vals[(i / 7 + i + 1) % 7]]
        })
        .collect()
}

/// the imaginary parts of a complex row: `min`, `max` and the comparison ignore them
fn imag(row: usize, k: usize) -> f64 {
    (10 * row + k) as f64 + 0.5
}

fn config(ty: &str, complex: bool, fast_complex: bool) -> Config {
    let mut c = Config::from_name(ty, 0).unwrap();
    c.set_symbolica(true);
    c.set_simd(false);
    c.set_opt_level(2);
    c.set_complex(complex);
    c.set_fast_complex(fast_complex);
    c
}

/// The saved application (x, y, t, f) -> (the operation's result, a value it must leave alone)
fn program(c: &Config, case: &Case) -> Vec<u8> {
    let xs = ["x", "y", "t", "f"].map(var);
    let outs = [&xs[0] + &xs[1], &xs[2] + &xs[3]];
    let model = Compiler::with_config(c.clone())
        .compile_params(&[], &outs, &xs)
        .unwrap();
    let mut v: Value = serde_json::from_str(&model.to_json().unwrap()).unwrap();
    let g = |n: u8| json!({ "Gen": n });
    let k = if c.is_complex() { 2 } else { 1 };
    let mut code: Vec<Value> = (0..4u8)
        .map(|i| json!({"Load": {"dst": g(i), "loc": {"Param": k * i as u32}}}))
        .collect();
    code.push(json!({"Bi": {"op": "LittleThan", "dst": g(4), "s1": g(0), "s2": g(1)}}));
    code.push(case.op.clone());
    code.push(json!({"Save": {"src": g(case.dst), "loc": {"Mem": 0}}}));
    code.push(json!({"Save": {"src": g(kept(case)), "loc": {"Mem": k}}}));
    code.push(json!("End"));
    v["mir"]["code"] = code.into();
    v["format_version"] = 3.into();
    let app = Application::from_json(&v.to_string(), c).unwrap();
    let mut bytes = Vec::new();
    app.save(&mut bytes).unwrap();
    assert_eq!(bytes[8], 6, "the .sjb version");
    bytes
}

fn kept(case: &Case) -> u8 {
    if case.dst == 2 {
        3
    } else {
        2
    }
}

fn dir(name: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("select")
        .join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Writes the object of `model` as `d/name.o`: the scalar kernel or the SIMD one of `lanes`
fn object(d: &Path, name: &str, model: &SavedModel, lanes: usize) {
    let target = model.object_target("elf").unwrap();
    let obj = match lanes {
        1 => model.object(name, target),
        n => model.object_simd(name, target, n),
    };
    let obj = obj.unwrap().build().unwrap();
    std::fs::write(d.join(format!("{}.o", name)), obj).unwrap();
}

/// Links the kernels `names` of `d` into a C program, runs it, and gives each kernel's outputs
/// at `points`, as bits. A SIMD kernel takes `lanes` points at once, each number a vector.
fn run(
    d: &Path,
    names: &[String],
    points: &[Vec<f64>],
    count_out: usize,
    lanes: usize,
    arm: bool,
) -> Vec<Vec<Vec<u64>>> {
    let count_in = points[0].len();
    let numbers: Vec<String> = points
        .chunks(lanes)
        .flat_map(|c| (0..count_in).flat_map(move |k| c.iter().map(move |p| p[k])))
        .map(|x| format!("{:#x}ull", x.to_bits()))
        .collect();
    let externs: String = names
        .iter()
        .map(|n| format!("int {n}(double *, const void *, size_t, const double *);\n"))
        .collect();
    let c = format!(
        "#include <stdio.h>\n#include <string.h>\n{externs}\
         static const unsigned long long P[] = {{{}}};\n\
         typedef int (*F)(double *, const void *, size_t, const double *);\n\
         static const F K[] = {{{}}};\n\
         int main(void) {{\n\
         for (size_t k = 0; k < sizeof K / sizeof *K; k++)\n\
         for (size_t i = 0; i < {}; i++) {{\n\
         _Alignas(64) double in[{size_in}], out[{size_out}] = {{0}};\n\
         memcpy(in, P + i * {size_in}, sizeof in);\n\
         if (K[k](out, NULL, 0, in) != 0) return 1;\n\
         for (int l = 0; l < {lanes}; l++) {{\n\
         for (int j = 0; j < {count_out}; j++) {{\n\
         unsigned long long b; memcpy(&b, out + j * {lanes} + l, 8); printf(\"%llx \", b); }}\n\
         puts(\"\"); }} }}\n\
         return 0; }}\n",
        numbers.join(","),
        names.join(","),
        points.len() / lanes,
        size_in = count_in * lanes,
        size_out = count_out * lanes,
    );
    std::fs::write(d.join("main.c"), c).unwrap();
    let mut cc = Command::new(if arm { "aarch64-linux-gnu-gcc" } else { "cc" });
    if arm {
        cc.arg("-static");
    }
    let out = cc
        .current_dir(d)
        .args(["-std=c11", "main.c", "-o", "main"])
        .args(names.iter().map(|n| format!("{}.o", n)))
        .arg("-lm")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let exe = d.join("main");
    let out = if arm {
        Command::new("qemu-aarch64").arg(&exe).output().unwrap()
    } else {
        Command::new(&exe).output().unwrap()
    };
    assert!(out.status.success(), "{:?}", out);
    let lines: Vec<Vec<u64>> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| {
            l.split_whitespace()
                .map(|v| u64::from_str_radix(v, 16).unwrap())
                .collect()
        })
        .collect();
    lines.chunks(points.len()).map(|c| c.to_vec()).collect()
}

/// the targets whose objects this machine can run: (symjit's name, whether under qemu)
fn targets() -> Vec<(&'static str, bool)> {
    let mut targets = Vec::new();
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) && common::have("cc") {
        targets.push(("amd-avx", false));
    }
    if cfg!(all(target_os = "linux", target_arch = "aarch64")) && common::have("cc") {
        targets.push(("arm", false));
    } else if common::have("qemu-aarch64") && common::have("aarch64-linux-gnu-gcc") {
        targets.push(("arm", true));
    }
    targets
}

/// what a SIMD kernel of `lanes` needs of this machine
#[cfg(target_arch = "x86_64")]
fn has_lanes(lanes: usize) -> bool {
    match lanes {
        4 => is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"),
        8 => is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512dq"),
        _ => true,
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn has_lanes(lanes: usize) -> bool {
    lanes == 1
}

#[test]
fn objects_select_as_symjit() {
    let (rows, cases) = (rows(), cases());
    for (ty, arm) in targets() {
        // fast complex: the packed generators; else the complexified MIR on the real ones
        for (complex, fast_complex, lanes) in [
            (false, false, 1),
            (true, false, 1),
            (true, true, 1),
            (false, false, 4),
            (true, false, 4),
            (false, false, 8),
            (true, false, 8),
        ] {
            if (arm || ty == "arm") && lanes > 1 || !has_lanes(lanes) {
                continue;
            }
            let what = format!("{ty}, complex {complex}, fast {fast_complex}, {lanes} lanes");
            let d = dir(&what.replace(", ", "_").replace(' ', "-"));
            let c = config(ty, complex, fast_complex);
            let names: Vec<String> = (0..cases.len()).map(|k| format!("k{}", k)).collect();
            for (case, name) in cases.iter().zip(&names) {
                let model = SavedModel::read(&mut &program(&c, case)[..]).unwrap();
                object(&d, name, &model, lanes);
            }
            let parts = if complex { 2 } else { 1 };
            let points: Vec<Vec<f64>> = rows
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    (0..4)
                        .flat_map(|k| [r[k], imag(i, k)].into_iter().take(parts))
                        .collect()
                })
                .collect();
            let got = run(&d, &names, &points, 2 * parts, lanes, arm);
            for (case, got) in cases.iter().zip(&got) {
                for (i, (row, got)) in rows.iter().zip(got).enumerate() {
                    let want: Vec<u64> = [(case.want)(row), kept(case)]
                        .into_iter()
                        .flat_map(|r| {
                            let k = r as usize;
                            [row[k], imag(i, k)].into_iter().take(parts)
                        })
                        .map(f64::to_bits)
                        .collect();
                    assert_eq!(got, &want, "{what}: {} at {row:?}", case.op);
                }
            }
        }
    }
}

#[test]
fn wasm_selects_as_symjit() {
    let (rows, d) = (rows(), dir("wasm"));
    let points: Vec<Vec<f64>> = rows.iter().map(|r| r.to_vec()).collect();
    let c = config("native", false, false);
    let bits = |x: f64| if x.is_nan() { f64::NAN } else { x }.to_bits();
    for (k, case) in cases().iter().enumerate() {
        let mut model = SavedModel::read(&mut &program(&c, case)[..]).unwrap();
        let path = d.join(format!("k{}.wasm", k));
        std::fs::write(&path, model.wasm().unwrap()).unwrap();
        let Some(got) = common::run_wasm(&path, "params", 0, 2, &points) else {
            return;
        };
        for (row, got) in rows.iter().zip(&got) {
            let want = [(case.want)(row), kept(case)].map(|r| bits(row[r as usize]));
            let got: Vec<u64> = got.iter().map(|&x| bits(x)).collect();
            assert_eq!(got, want, "{} at {row:?}", case.op);
        }
    }
}

const PARAMS: usize = 6;

/// t_k = p_k p_(k+1), then out_k = t_k t_(k+1) + t_(k+2) (indices mod 6): in compress mode, one
/// funclet of three arguments called six times
fn funclets(config: Config) -> Application {
    let mut ev = Translator::new(config);
    ev.set_num_params(PARAMS);
    let t = |k: usize| Slot::Temp(k % PARAMS);
    for k in 0..PARAMS {
        let p = [Slot::Param(k), Slot::Param((k + 1) % PARAMS)];
        ev.append_mul(&t(k), &p, 0).unwrap();
    }
    for k in 0..PARAMS {
        let a = Slot::Temp(PARAMS + k);
        ev.append_mul(&a, &[t(k), t(k + 1)], 0).unwrap();
        ev.append_add(&Slot::Out(k), &[a, t(k + 2)], 0).unwrap();
    }
    ev.compile().unwrap()
}

fn raws(mir: &Mir) -> usize {
    mir.code
        .iter()
        .filter(|q| {
            matches!(
                q,
                MirInstruction::Mov {
                    s1: Reg::Raw(_),
                    ..
                } | MirInstruction::Save {
                    src: Reg::Raw(_),
                    ..
                } | MirInstruction::SaveComplex {
                    xs: Reg::Raw(_),
                    ..
                }
            )
        })
        .count()
}

/// The MIR `promote` lowers in compress mode, which reads a funclet's arguments from their machine
/// registers (`Reg::Raw`), compiled by the object generators: the outputs of the saved MIR.
#[test]
fn raw_registers() {
    for (ty, arm) in targets() {
        for (complex, fast_complex) in [(false, false), (true, false), (true, true)] {
            let what = format!("{ty}, complex {complex}, fast {fast_complex}");
            let mut c = config(ty, complex, fast_complex);
            c.set_compress(true);
            c.set_opt_level(3);
            let app = funclets(c);
            let mut bytes = Vec::new();
            app.save(&mut bytes).unwrap();
            let read = || SavedModel::read(&mut &bytes[..]).unwrap();
            let saved = read();
            assert_eq!((raws(&saved.mir), raws(&saved.saved)), (0, 0), "{what}");

            // the MIR of the JIT's own kernel
            let mut lowered = read();
            let kinds = if fast_complex {
                vec![MirKind::FastComplex, MirKind::Original]
            } else {
                vec![MirKind::Wide, MirKind::Shared]
            };
            let mir = kinds
                .iter()
                .filter_map(|k| app.mirs.get(*k))
                .find(|m| raws(m) > 0)
                .unwrap_or_else(|| panic!("{what}: no raw registers"))
                .clone();
            if let Some(n) = mir.count_stack {
                lowered.prog.builder.count_stack = Some(n);
            }
            assert!(
                to_ssa(&mir).is_err(),
                "{what}: raw registers have no SSA form"
            );
            if fast_complex {
                lowered.saved = mir;
            } else {
                lowered.mir = mir;
            }

            let d = dir(&format!(
                "raw_{}",
                what.replace(", ", "_").replace(' ', "-")
            ));
            object(&d, "saved", &saved, 1);
            object(&d, "lowered", &lowered, 1);
            let parts = if complex { 2 } else { 1 };
            let points: Vec<Vec<f64>> = (0..9)
                .map(|i| {
                    (0..PARAMS * parts)
                        .map(|k| 0.3 * k as f64 - 0.7 + 0.1 * i as f64)
                        .collect()
                })
                .collect();
            let names = ["saved".to_string(), "lowered".to_string()];
            let got = run(&d, &names, &points, PARAMS * parts, 1, arm);
            assert_eq!(got[0], got[1], "{what}");

            // and the values themselves
            for (p, got) in points.iter().zip(&got[0]) {
                let z = |k: usize| {
                    let k = k % PARAMS * parts;
                    Complex::new(p[k], if complex { p[k + 1] } else { 0.0 })
                };
                let t = |k: usize| z(k) * z(k + 1);
                for k in 0..PARAMS {
                    let want = t(k) * t(k + 1) + t(k + 2);
                    let re = f64::from_bits(got[k * parts]);
                    assert!((re - want.re).abs() < 1e-13, "{what}: {re} {want}");
                }
            }
        }
    }
}

/// `.ssa` files take their version from the MIR, as `.sjb` files do; sjbinfo names the
/// instructions and the options of the second bitmap
#[test]
fn versions_and_report() {
    let d = dir("report");
    let mut c = config("native", false, false);
    c.set_promote(true);
    let version = |bytes: &[u8]| {
        let model = SsaModel::from_saved(SavedModel::read(&mut &bytes[..]).unwrap()).unwrap();
        let mut ssa = Vec::new();
        model.write(&mut ssa).unwrap();
        SsaModel::read(&mut &ssa[..]).unwrap();
        ssa[8]
    };
    let mut plain = Vec::new();
    funclets(c.clone()).save(&mut plain).unwrap();
    assert_eq!((plain[8], version(&plain)), (5, 5));
    let cases = cases();
    let select = program(&c, &cases[0]);
    assert_eq!(version(&select), 6);

    let path = d.join("select.sjb");
    std::fs::write(&path, &select).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_sjbinfo"))
        .arg(&path)
        .output()
        .unwrap();
    let report = String::from_utf8_lossy(&out.stdout);
    for text in ["sjb version 6", "%  select\n", "promote"] {
        assert!(report.contains(text), "{text}: {report}");
    }
}

/// A MIR with registers only the AVX-512 kernel has (`Gen(14)` is xmm16) is refused by the other
/// object generators, not encoded as another register.
#[test]
fn registers_a_kernel_does_not_have() {
    let c = config("amd-avx", false, false);
    let g = |n: u8| json!({ "Gen": n });
    let case = Case {
        op: json!({"Select": {"dst": g(14), "cond": g(4), "true_val": g(2), "false_val": g(3)}}),
        dst: 14,
        want: Box::new(|r| if r[0] < r[1] { 2 } else { 3 }),
    };
    let model = SavedModel::read(&mut &program(&c, &case)[..]).unwrap();
    let target = model.object_target("elf").unwrap();
    assert!(model.object_simd("k", target, 8).is_ok());
    for result in [model.object("k", target), model.object_simd("k", target, 4)] {
        let message = result.err().expect("not refused").to_string();
        assert!(message.contains("Gen(14)"), "{message}");
    }
}
