# Storage check: Kingston FURY Renegade G5 2 TB (`KINGSTON SFYR2S2T0`)

Follow-up to the original `loki-io` benchmarks (which ran on the 1 TB Gen4
`CT1000P3PSSD8` at `E:`). This machine also has a 2 TB Kingston Gen5 NVMe as
`C:`. Both drives were measured in the same session.

## Identified hardware

| Disk | Model string | Volume | Capacity | Bus / link |
|---|---|---|---|---|
| Kingston Gen5 | `KINGSTON SFYR2S2T0` (FURY Renegade G5 2 TB) | `C:` (NTFS) | 2,048,408,248,320 B (~2.05 TB; ~1.39 TB free) | NVMe, PCIe **5.0 x4** (PnP `CurrentLinkSpeed=5`, `CurrentLinkWidth=4`, max 5/4) |
| Crucial Gen4 | `CT1000P3PSSD8` (P3 Plus 1 TB) | `E:` (NTFS) | 1,000,204,886,016 B (~1.0 TB) | NVMe, PCIe 4.0 x4 |

Other disks (not benchmarked): `EVM SSD` 256 GB NVMe (`F:`), Samsung PSSD T7
500 GB USB (`G:`), ST1000VX005 1 TB SATA HDD (`D:`), USB card reader (`H:`/`I:`).

Caveats: `C:` is the Windows system volume (OS/background activity), both runs
are single spot runs (not medians), and NTFS/OS caching is bypassed with
`FILE_FLAG_NO_BUFFERING` on 4 KiB-aligned offsets/lengths. Treat differences of
a few percent as noise.

## 4 KiB `loki-io` benchmark (`examples/bench.rs`, release)

64 MiB preallocated container, 32,768 requests per row (128 MiB; sequential =
two passes), random/sequential 4 KiB blocks, unbuffered `AlignedFile`:

| Workload (queue depth) | Crucial Gen4 `E:` (32 workers) | Kingston Gen5 `C:` (32 workers) | Kingston Gen5 (64 workers) |
|---|---:|---:|---:|
| Random 4 KiB read, QD1 | 15,854 IOPS / 61.9 MiB/s | 19,779 / 77.3 | 19,767 / 77.2 |
| Random 4 KiB read, QD16 | 115,874 / 452.6 | 153,308 / 598.9 | 152,982 / 597.6 |
| Random 4 KiB read, QD64 | 252,341 / 985.7 | 336,362 / 1,313.9 | 355,030 / 1,386.8 |
| Random 4 KiB read, QD256 | 341,338 / 1,333.4 | **472,078 / 1,844.1** | **636,323 / 2,485.6** |
| Sequential 4 KiB read, QD256 | 210,426 / 822.0 | **480,003 / 1,875.0** | **650,200 / 2,539.8** |
| Random 4 KiB write, QD256 | 700,854 / 2,737.7 | 610,561 / 2,385.0 | 574,973 / 2,246.0 |
| Sequential 4 KiB write, QD256 | 667,182 / 2,606.2 | 599,364 / 2,341.3 | 540,947 / 2,113.1 |

- Gen5 read advantage is large: **+38% random 4 KiB read IOPS** at default 32
  workers, **+87%** with `--workers 64` (636k IOPS / 2.49 GiB/s random,
  650k IOPS / 2.54 GiB/s sequential 4 KiB), and **+50% to +128%** on sequential
  4 KiB reads across depths.
- 4 KiB writes are similar or slightly higher on the Gen4 drive in this run
  (Crucial 701k vs Kingston 611k random IOPS at 32 workers). The Crucial drive
  appears to absorb small writes very well; Gen5's advantage shows up on reads
  and on large blocks (below). This is a single-run observation, not a stable
  ordering for writes.
- The mapped `loki-io` engine still uses synchronous worker threads; `--workers
  64` helps Gen5 at high queue depth for reads but does not improve 4 KiB
  writes here.

## Large-block sequential (custom `loki_io::AlignedFile` harness, 1 GiB file)

A small temporary harness (outside the repo) wrote/read a 1 GiB unbuffered
container with `AlignedFile::write_at` / `read_at` and multi-block
`AlignedBuffer`s (same aligned-file backend, without the 4 KiB IoLink batching).
Timed write phase then `flush`, then timed read phase:

| Block / threads | Crucial Gen4 `E:` write | Crucial Gen4 `E:` read | Kingston Gen5 `C:` write | Kingston Gen5 `C:` read |
|---|---:|---:|---:|---:|
| 64 KiB / 1 | 1.84 GiB/s | 1.10 GiB/s | 2.29 GiB/s | 2.35 GiB/s |
| 1 MiB / 1 | 3.93 GiB/s | 2.82 GiB/s | **8.10 GiB/s** | **7.79 GiB/s** |
| 1 MiB / 4 | 2.39 GiB/s | 4.82 GiB/s | 6.88 GiB/s | **13.70 GiB/s** |
| 4 MiB / 1 | 3.94 GiB/s | 3.73 GiB/s | **9.58 GiB/s** | **8.73 GiB/s** |

- With ≥1 MiB transfers the Gen5 drive reads **2.8–3.2× faster** (up to
  13.7 GiB/s with 4 threads) and writes **2.1–2.4× faster** than the Gen4 drive.
- The original 4 KiB `loki-io` engine's wave/batch path remains 4 KiB-request
  oriented; for multi-megabyte paging/streaming transfers, using multi-block
  `AlignedFile::read_at`/`write_at` (or larger pages) is required to approach
  Gen5 speeds.

## Practical implications for Loki

- Prefer the Kingston Gen5 volume (`C:` / its `%TEMP%`) for read-heavy storage
  workloads such as `--kv-page-dir`, expert/page containers, and snapshot
  directories; the system drive has plenty of free space (~1.39 TB) but shares
  I/O with Windows.
- For high-queue-depth 4 KiB read workloads on Gen5, raising `IoLink` worker
  count toward 64 improved read throughput from 472k to 636k IOPS in this
  bench; the default 32 remains balanced for small writes.
- **Research-model update:** the trillion-scale report used the conservative
  Gen4 measurement (1.25 GB/s 4 KiB random, 4.5 GB/s sequential). With the
  Gen5 drive's measured 4 KiB random read (~2.5 GiB/s = 2.67 GB/s) the NVMe
  byte budget at 150 tok/s rises from ~7.1 MB/token to **~15 MB/token**; the
  large-block sequential read (~13.7 GiB/s = 14.7 GB/s) would allow **~83
  MB/token** in an idealized sequential stream (or ~15.7 MB/token at ~9 GB/s
  single-thread write/read). This does **not** change the verdicts for 300 GB+
  checkpoints: their active bytes/token are GBs, so steady-state NVMe misses
  must still be below ~1–4% (random 4 KiB) and NVMe remains a cold/prefill
  tier, not a 150 tok/s decode tier. It does make the Gen5 drive more attractive
  for paged KV / expert cache disk tiers and large-block streaming.

Raw benchmark commands: `cargo run --release -p loki-io --example bench -- --path
<container> [--workers N]` (see `crates/loki-io/README.md`).
