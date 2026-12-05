# NGramCPS reproduction and limited checks

These files accompany an issue report; they are synthetic tests, not new Busy Beaver results. The upstream base is `d5bec58c54b0666b0e3ed816ed51d1fc9901ce4b`.

## Environment

NVIDIA RTX PRO 6000 Blackwell Max-Q (compute capability 12.0, 188 SMs, 95 GiB), driver 595.112.07, CUDA toolkit 13.1 (`nvcc` 13.1.115). Built in a Linux container using `nvcc -O3 -arch=native -std=c++17`. The program reported `BLOCKS_PER_SM=4`, 256 threads per block, 752 blocks and 192,512 total threads.

## Observations

- `baseline-documented.stdout.txt`: the upstream code was run with `test_holdouts.txt --round1 --round2 --round3 --output-base baseline-documented`. Each round printed 8 processed, but outcome counters showed 0, 1, and 0 respectively. All eight inputs ended up in the final unknown list. The exact bundled input is `test_holdouts.txt` in the repository root.
- `baseline-oracle.stdout.txt`: on 300 synthetic cases at radius 2, upstream printed 300 processed but outcome counters were zero, and all inputs ended in the final unknown list.
- `init-host.stdout.txt`: upstream plus only host-initialized unknown results. Outcome counters were still zero, and all 300 records were written as unknown; the existing log calls these `timeout` even if skipped.
- `combined-host.stdout.txt`: the branch's combined work-queue and initialization changes reported 195 non-halting and 105 unknown. `gpu-nonhalt.txt` contains the corresponding GPU results.
- `batch-mixed.stdout.txt` and `batch-mixed-n4.stdout.txt`: a previous run of the work-queue fix, before result initialization was added, on `sanity-mixed.txt` (257 records alternating two obvious looping/halting machines). Both shared and global kernels reported 129 non-halting and 128 unknown. This is not a rigorous soundness test.

Skipped records happened to end up unknown in the upstream runs. Their result bytes were not initialized by the program, so those runs cannot establish what other runs would do. No false non-halting result was observed.

## Reference comparison

`reference-results.json` contains 300 deterministic random five-state inputs and outcomes from [Nathan-Fenner/bb-simple-n-gram-cps](https://github.com/Nathan-Fenner/bb-simple-n-gram-cps) at `887cf34a8d2533f150e89ce9313b766aec5603a3`, radius 2. `gpu-input.txt` pads those inputs with two unreachable halting states. Inputs were generated with Python `random.Random(404)`: for each of 10 transitions, use `---` with probability 0.13; otherwise choose a random bit, `L` or `R`, and a state from `A` through `E`.

Build that reference with `cargo build --release --locked`, then run:

```sh
python3 check_comparison.py /path/to/bb-simple-n-gram-cps/target/release/simple-ngram-bb
```

The script reruns the reference and compares it with the saved GPU output. It reports 195 non-halting and 105 unknown for both. All 105 unknown cases reach a halt transition within 13 transition checks in a simple simulator. All 195 non-halting cases were classified in round 1 at `n=2`. These are easy cases and both implementations use the same general method; agreement is not independent formal verification, and it does not establish accuracy on live BB(7) holdouts or efficacy at larger radii.

The experimental branch has not been benchmarked and does not provide independently checkable certificates. The parser remains permissive. No community holdout list was processed.
