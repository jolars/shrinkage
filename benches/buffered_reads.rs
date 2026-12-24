//! Warm-cache binary reads. Run each sample in a fresh process for peak RSS.

use shrinkage::experimental::{DEFAULT_BLOCK_ELEMENTS, buffered_block_shape};
use shrinkage::lazymatrix::{
    BinaryLayout::{self, ColumnMajor, RowMajor},
    BinaryMatrix, BufferedMatrix, DenseBlock, MatrixShape, ReadBlock,
};
use std::{
    env,
    fs::{self, File},
    hint::black_box,
    io::{BufWriter, Read, Write},
    ops::ControlFlow,
    path::Path,
    process::Command,
    time::Instant,
};

const ROUNDS: usize = 9;
const COLUMNS: usize = 8;
const DESIGNS: [(usize, usize); 2] = [(8192, 128), (2048, 512)];

#[derive(Clone, Copy)]
enum Operation {
    Scan,
    Column,
    Gather,
}

#[derive(Clone, Copy)]
struct Case {
    rows: usize,
    cols: usize,
    layout: BinaryLayout,
    op: Operation,
    block: [usize; 2],
}

impl Case {
    fn file(self, dir: &Path) -> std::path::PathBuf {
        dir.join(format!("{}-{}-{:?}.bin", self.rows, self.cols, self.layout))
    }

    fn open(self, dir: &Path) -> BinaryMatrix {
        BinaryMatrix::open(self.file(dir), [self.rows, self.cols], self.layout).unwrap()
    }

    fn label(self) -> String {
        let layout = match self.layout {
            RowMajor => "row",
            ColumnMajor => "column",
        };
        let op = match self.op {
            Operation::Scan => "scan",
            Operation::Column => "column",
            Operation::Gather => "gather",
        };
        let [h, w] = self.block;
        format!("{}x{}\t{layout}\t{op}\t{h}x{w}", self.rows, self.cols)
    }
}

fn value(row: usize, col: usize) -> f64 {
    (row * 1024 + col + 1) as f64
}

fn cases(dir: &Path, prepare: bool) -> Vec<Case> {
    let mut cases = Vec::new();
    for (rows, cols) in DESIGNS {
        for layout in [RowMajor, ColumnMajor] {
            let base = Case {
                rows,
                cols,
                layout,
                op: Operation::Scan,
                block: [512, 64],
            };
            if prepare {
                let mut file = BufWriter::new(File::create(base.file(dir)).unwrap());
                for k in 0..rows * cols {
                    let x = match layout {
                        RowMajor => value(k / cols, k % cols),
                        ColumnMajor => value(k % rows, k / rows),
                    };
                    file.write_all(&x.to_le_bytes()).unwrap();
                }
                file.flush().unwrap();
            }
            let native = buffered_block_shape(&base.open(dir), DEFAULT_BLOCK_ELEMENTS);
            for block in [
                [DEFAULT_BLOCK_ELEMENTS / cols, cols],
                [512, 64],
                [rows, DEFAULT_BLOCK_ELEMENTS / rows],
            ] {
                cases.push(Case { block, ..base });
            }
            for height in [256, rows] {
                cases.push(Case {
                    op: Operation::Column,
                    block: [height, 1],
                    ..base
                });
            }
            if layout == RowMajor {
                cases.push(Case {
                    op: Operation::Gather,
                    block: native,
                    ..base
                });
            }
        }
    }
    cases
}

// A single read of /proc/self/io includes the preceding snapshot's syscall
// and bytes in the next snapshot. Remove those before reporting payload I/O.
fn io_snapshot() -> (u64, u64, u64) {
    let mut bytes = [0; 1024];
    let len = File::open("/proc/self/io")
        .unwrap()
        .read(&mut bytes)
        .unwrap();
    let text = std::str::from_utf8(&bytes[..len]).unwrap();
    (counter(text, "rchar:"), counter(text, "syscr:"), len as u64)
}

fn counter(text: &str, name: &str) -> u64 {
    text.lines()
        .find_map(|line| line.strip_prefix(name))
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

fn scan(
    reader: &BinaryMatrix,
    block: [usize; 2],
    buffer: &mut [f64],
    mut visit: impl FnMut(usize, usize, DenseBlock<'_, f64>),
) {
    let _ = BufferedMatrix::with_buffer(reader, block, buffer)
        .scan(|i, j, b| {
            visit(i, j, b);
            ControlFlow::<()>::Continue(())
        })
        .unwrap();
}

fn worker(case: Case, dir: &Path, round: usize) {
    let reader = case.open(dir);
    let [height, width] = case.block;
    let direct = matches!(case.op, Operation::Column);
    let mut scratch = vec![0.; if direct { 0 } else { height * width }];
    let mut output = vec![
        0.;
        if matches!(case.op, Operation::Scan) {
            0
        } else {
            case.rows
        }
    ];
    let workspace = (scratch.len() + output.len()) * size_of::<f64>();
    let column = |k: usize| (round * 17 + k * 53) % case.cols;
    let read_column = |j: usize, scratch: &mut [f64], out: &mut [f64]| {
        for (k, dst) in out.chunks_mut(height).enumerate() {
            let rows = k * height..k * height + dst.len();
            if direct {
                reader.read_block(rows, j..j + 1, dst).unwrap();
            } else {
                let block = reader.read_block(rows, 0..case.cols, scratch).unwrap();
                for (i, x) in dst.iter_mut().enumerate() {
                    *x = block.get(i, j);
                }
            }
        }
    };

    // Warm up and verify coordinates independently of block order.
    if matches!(case.op, Operation::Scan) {
        let mut seen = 0;
        scan(&reader, case.block, &mut scratch, |i, j, block| {
            for row in 0..block.nrows() {
                for col in 0..block.ncols() {
                    assert_eq!(block.get(row, col), value(i + row, j + col));
                }
            }
            seen += block.values().len();
        });
        assert_eq!(seen, case.rows * case.cols);
    } else {
        for k in 0..COLUMNS {
            read_column(column(k), &mut scratch, &mut output);
            for (i, &x) in output.iter().enumerate() {
                assert_eq!(x, value(i, column(k)));
            }
        }
    }

    // Amortize timer overhead for contiguous scans and short column reads.
    // Keep the same eight column indices for every method within a round.
    let repetitions = match case.op {
        Operation::Scan if case.block == buffered_block_shape(&reader, DEFAULT_BLOCK_ELEMENTS) => 8,
        Operation::Scan => 1,
        Operation::Column if case.layout == ColumnMajor => 16 * COLUMNS,
        _ => COLUMNS,
    };
    let (bytes, calls, overhead) = io_snapshot();
    let start = Instant::now();
    for k in 0..repetitions {
        if matches!(case.op, Operation::Scan) {
            scan(&reader, case.block, &mut scratch, |_, _, block| {
                black_box(block.values());
            });
        } else {
            read_column(column(k % COLUMNS), &mut scratch, &mut output);
            black_box(&output);
        }
    }
    let elapsed = start.elapsed().as_secs_f64() * 1e6 / repetitions as f64;
    let (end_bytes, end_calls, _) = io_snapshot();
    let payload = end_bytes - bytes - overhead;
    let expected = case.rows * (if direct { 1 } else { case.cols }) * size_of::<f64>();
    assert_eq!(payload, (expected * repetitions) as u64);
    let reads = (end_calls - calls - 1) as f64 / repetitions as f64;
    let peak = counter(&fs::read_to_string("/proc/self/status").unwrap(), "VmHWM:");
    let bytes = payload / repetitions as u64;
    println!("{elapsed} {reads} {bytes} {workspace} {peak}");
}

fn main() {
    let args: Vec<_> = env::args_os().collect();
    if args.get(1).is_some_and(|arg| arg == "--worker") {
        let dir = Path::new(&args[2]);
        let index: usize = args[3].to_str().unwrap().parse().unwrap();
        let round = args[4].to_str().unwrap().parse().unwrap();
        worker(cases(dir, false)[index], dir, round);
        return;
    }
    assert!(
        Path::new("/proc/self/io").exists(),
        "this benchmark requires Linux procfs"
    );
    let dir = tempfile::tempdir().unwrap();
    let cases = cases(dir.path(), true);
    let mut samples = vec![Vec::new(); cases.len()];
    let exe = env::current_exe().unwrap();
    for round in 0..ROUNDS {
        for k in 0..cases.len() {
            let id = (k + round * 5) % cases.len();
            let result = Command::new(&exe)
                .arg("--worker")
                .arg(dir.path())
                .arg(id.to_string())
                .arg(round.to_string())
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "{}: {}",
                cases[id].label(),
                String::from_utf8_lossy(&result.stderr)
            );
            let fields: [f64; 5] = String::from_utf8(result.stdout)
                .unwrap()
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            samples[id].push(fields);
        }
    }
    println!(
        "shape\tlayout\toperation\tblock\tmedian_us\tq1_us\tq3_us\treads\tbytes\tworkspace_bytes\tpeak_rss_kib"
    );
    for (case, mut runs) in cases.into_iter().zip(samples) {
        runs.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let [median, reads, bytes, workspace, _] = runs[ROUNDS / 2];
        assert!(runs.iter().all(|r| r[1..4] == [reads, bytes, workspace]));
        let q1 = runs[ROUNDS / 4][0];
        let q3 = runs[3 * ROUNDS / 4][0];
        let peak = runs.iter().map(|r| r[4]).fold(0., f64::max);
        println!(
            "{}\t{median:.3}\t{q1:.3}\t{q3:.3}\t{reads}\t{bytes}\t{workspace}\t{peak}",
            case.label()
        );
    }
}
