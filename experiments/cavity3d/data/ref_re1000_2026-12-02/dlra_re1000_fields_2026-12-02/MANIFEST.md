# Re=1000 full-order fields of the lid-driven cube (2 December 2026)

**What this is:** the dense full-order (FOM) velocity fields behind every Re=1000
result of the paper, for N = 64, 96, 128, 192 and 256. They are of two kinds:
- the prepared starts;
- the reference FOM states each run is compared with.

**Why it saves time:** with these files the DLRA runs can be repeated without
redoing the full-order preparation. Preparing the N=256 start alone took about
20 h on one core.

**Layout:** the paths are those of `experiments/paper_results/` in the dev
repository, unchanged. To use the frozen run scripts included here, set
`TN=<this folder>/track_n_continuation_2026-09-24`.

To check the files: `sha256sum -c SHA256SUMS` in this folder.

## How the fields were made

- **Build and solver.** Every field comes from commit `bc9248d`, solver
  `akwp fomfft` with `DLRA_AKWP_FOM=etd2:inc`. That is the matched exponential
  FOM with incremental pressure correction, the FOM of the paper. Each run's log
  (`fomfft*.log`) names the commit, the start and `DLRA_T_END`.
- **File format.** Each `.bin` holds a 40-byte header, then u, v and w on the
  interior faces, (N−1)·N² values each, in double precision. It is written and
  read by `write_field_bin`/`read_field_bin` in `experiments/cavity3d`.

The fields form one chain:

1. **`steady_p20/`.** At N=64, 96 and 128, the FOM runs from rest to t=30 and
   is then continued for 20 more units to steady state. Re=1000 is not yet
   steady at t=30; see `track_n_continuation_2026-09-24/SUMMARY.md` §1.
2. **`seq<N>_T<T>[_ranks]/src/data/velfield_Re1000_N<N>.bin`: the start.** A
   coarser steady FOM field, interpolated to N and projected onto discretely
   divergence-free fields by `benchmark_dlra velfield <Nc> <N> 1000`. In the
   `_ranks` folders Nc = N, so the interpolation is the identity and only the
   projection acts. `src/velfield.log` records each transfer.
3. **`seq<N>_T<T>[_ranks]/data/akwp_fom_Re1000_N<N>.bin`: the reference.**
   The FOM state after T units from that start. In each folder the DLRA runs
   started from the same field.

| N | start (V) | reference (F) | notes |
|---|---|---|---|
| 64 | `seq64_T15_ranks/src/data/` | `seq64_T15_ranks/data/` | start: steady N=64; T=15 |
| 96 | `seq96_T15_ranks/src/data/` | `seq96_T15_ranks/data/` | start: steady N=96; T=15 |
| 64, 96, 128 | — | `steady_p20/data/` | steady fields (t=30+20); also the sources of the starts |
| 128 | `seq128_T10/src/data/` | `seq128_T20/data/` | start: steady N=96; reference continued to T=20 |
| 192 | `seq192_T10/src/data/` | `seq192_T20/data/` | start: steady N=128; reference continued to T=20 |
| 256 | `seq256_T10/src/data/` | `seq256_T10/data/` | start: the N=192 field; T=10 |

`run_sync_re1000.frozen.sh` and `run_sync_re1000_fom.frozen.sh` show exactly
which V/F pair each run of the paper used. They come from
`track_zk_sync_re1000_2026-10-04`, the Re=1000 regeneration behind the paper,
and are included here.

## Using the fields

- **Start.** Set `DLRA_AKWP_START=<start file>` for `benchmark_dlra akwp …`.
- **In-run comparison.** Put the reference into the run directory as
  `data/akwp_fom_Re1000_N<N>.bin`, and the `akwp` driver compares with it
  during the run.
  - That comparison loads the dense field and adds about 770 MiB at N=256.
  - Leave the file out of runs that measure memory, and compare afterwards.
- **Check the FOM on `main` first.** The new defaults change the DLRA, not the
  FOM. The FOM was bitwise unchanged up to the linear-cost branch of
  2 December: there, the FOM reproduced these fields bit for bit. Before
  relying on the fields with `main`, check this with a short FOM run from one
  of the starts. The N ≤ 96 fields are cheap to regenerate if needed.

## Also included

- **Provenance:**
  - the logs of every listed run (`fomfft*.log`, `dlra_r*.log`,
    `src/velfield.log`);
  - the frozen sequencing scripts;
  - the track SUMMARY.
- **Archived DLRA logs:** these come from the old code, and are useful only to
  compare against reruns.
