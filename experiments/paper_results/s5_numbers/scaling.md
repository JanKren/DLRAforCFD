# Section 5.4 timings (plot_s5_scaling.py)

ms/step [min-max over repetitions], memory MiB; DLRA (R1S): mean over steps 100-199,
largest VmRSS over those steps, overall peak of the run, width-check retries of the
phi-sum (6 per step) and corrector (2 per step) roundings over steps 100-199

DLRA r=8 N=64: 8.8 [8.7-8.9, n=3] 16 MiB (memory run: overall peak 16 MiB; default allocator: window 16, overall peak 16 MiB; retries phi 0/600, corrector 0/200)
DLRA r=8 N=128: 11.1 [11.1-11.5, n=3] 17 MiB (memory run: overall peak 18 MiB; default allocator: window 18, overall peak 18 MiB; retries phi 0/600, corrector 0/200)
DLRA r=8 N=256: 16.4 [16.3-16.5, n=3] 21 MiB (memory run: overall peak 21 MiB; default allocator: window 22, overall peak 22 MiB; retries phi 0/600, corrector 0/200)
DLRA r=8 N=512: 27.8 [26.9-27.8, n=3] 30 MiB (memory run: overall peak 30 MiB; default allocator: window 30, overall peak 30 MiB; retries phi 0/600, corrector 0/200)
DLRA r=8 N=1024: 52.7 [52.5-53.1, n=3] 46 MiB (memory run: overall peak 47 MiB; default allocator: window 47, overall peak 47 MiB; retries phi 0/600, corrector 0/200)
DLRA r=8 N=2048: 109.1 [109.1-109.1, n=1] 80 MiB (memory run: overall peak 82 MiB; default allocator: window 81, overall peak 82 MiB; retries phi 0/600, corrector 0/200)
DLRA r=8 N=4096: 223.8 [223.8-223.8, n=1] 135 MiB (memory run: overall peak 135 MiB; default allocator: window 152, overall peak 152 MiB; retries phi 0/600, corrector 0/200)
DLRA r=16 N=64: 29.1 [29.0-29.7, n=3] 22 MiB (memory run: overall peak 22 MiB; default allocator: window 23, overall peak 23 MiB; retries phi 0/600, corrector 0/200)
DLRA r=16 N=128: 34.4 [34.0-35.6, n=3] 26 MiB (memory run: overall peak 26 MiB; default allocator: window 26, overall peak 26 MiB; retries phi 0/600, corrector 0/200)
DLRA r=16 N=256: 44.6 [44.4-45.8, n=3] 32 MiB (memory run: overall peak 32 MiB; default allocator: window 32, overall peak 32 MiB; retries phi 0/600, corrector 0/200)
DLRA r=16 N=512: 69.3 [69.1-70.4, n=3] 46 MiB (memory run: overall peak 46 MiB; default allocator: window 46, overall peak 46 MiB; retries phi 0/600, corrector 0/200)
DLRA r=16 N=1024: 123.3 [121.7-124.3, n=3] 73 MiB (memory run: overall peak 75 MiB; default allocator: window 76, overall peak 108 MiB; retries phi 0/600, corrector 0/200)
DLRA r=16 N=2048: 238.0 [238.0-238.0, n=1] 121 MiB (memory run: overall peak 121 MiB; default allocator: window 137, overall peak 206 MiB; retries phi 0/600, corrector 0/200)
DLRA r=16 N=4096: 490.5 [490.5-490.5, n=1] 227 MiB (memory run: overall peak 227 MiB; default allocator: window 257, overall peak 257 MiB; retries phi 0/600, corrector 0/200)
DLRA r=24 N=64: 88.4 [87.7-89.2, n=3] 39 MiB (memory run: overall peak 39 MiB; default allocator: window 39, overall peak 39 MiB; retries phi 31/600, corrector 0/200)
DLRA r=24 N=128: 98.0 [97.4-100.5, n=3] 44 MiB (memory run: overall peak 44 MiB; default allocator: window 45, overall peak 44 MiB; retries phi 5/600, corrector 0/200)
DLRA r=24 N=256: 120.3 [117.9-120.8, n=3] 54 MiB (memory run: overall peak 54 MiB; default allocator: window 58, overall peak 58 MiB; retries phi 1/600, corrector 0/200)
DLRA r=24 N=512: 169.9 [168.5-170.1, n=3] 72 MiB (memory run: overall peak 72 MiB; default allocator: window 95, overall peak 95 MiB; retries phi 17/600, corrector 0/200)
DLRA r=24 N=1024: 255.4 [252.0-255.6, n=3] 107 MiB (memory run: overall peak 107 MiB; default allocator: window 165, overall peak 165 MiB; retries phi 30/600, corrector 0/200)
DLRA r=24 N=2048: 445.7 [445.7-445.7, n=1] 175 MiB (memory run: overall peak 175 MiB; default allocator: window 206, overall peak 302 MiB; retries phi 38/600, corrector 0/200)
DLRA r=24 N=4096: 883.8 [883.8-883.8, n=1] 324 MiB (memory run: overall peak 325 MiB; default allocator: window 633, overall peak 638 MiB; retries phi 89/600, corrector 2/200)
DLRA N=1024 r=8: 52.7 [52.5-53.1, n=3] 46 MiB (memory run: overall peak 47 MiB; default allocator: window 47, overall peak 47 MiB; retries phi 0/600, corrector 0/200)
DLRA N=1024 r=12: 83.5 [83.4-83.6, n=3] 60 MiB (memory run: overall peak 60 MiB; default allocator: window 60, overall peak 60 MiB; retries phi 0/600, corrector 0/200)
DLRA N=1024 r=16: 123.3 [121.7-124.3, n=3] 73 MiB (memory run: overall peak 75 MiB; default allocator: window 76, overall peak 108 MiB; retries phi 0/600, corrector 0/200)
DLRA N=1024 r=24: 255.4 [252.0-255.6, n=3] 107 MiB (memory run: overall peak 107 MiB; default allocator: window 165, overall peak 165 MiB; retries phi 30/600, corrector 0/200)
DLRA N=1024 r=32: 560.8 [559.6-561.6, n=3] 146 MiB (memory run: overall peak 146 MiB; default allocator: window 228, overall peak 229 MiB; retries phi 314/600, corrector 3/200)
DLRA N=1024 r=48: 2282.2 [2282.2-2282.2, n=1] 291 MiB (memory run: overall peak 291 MiB; default allocator: window 379, overall peak 379 MiB; retries phi 600/600, corrector 227/200)
orthogonal r=16 N=64: 123.9 [123.7-123.9, n=3] 32 MiB
orthogonal r=16 N=128: 1198.5 [1193.0-1198.7, n=3] 121 MiB
orthogonal r=16 N=256: 18574.6 [18515.0-19088.2, n=3] 811 MiB
FOM akwp N=64: 32.0 [31.9-32.5, n=5] 83 MiB
FOM akwp N=96: 124.2 [123.2-124.9, n=5] 255 MiB
FOM akwp N=128: 339.1 [333.6-350.6, n=5] 588 MiB
FOM akwp N=192: 1225.2 [1220.0-1235.3, n=5] 1957 MiB
FOM akwp N=256: 3076.6 [2993.9-3128.7, n=5] 4622 MiB
FOM memprobe (Lawson) N=512: 24977.7 [24977.7-24977.7, n=1] 21558 MiB

## complexity check beyond N=4096 (R8 scaling_probe, rank 16, one step)

N=512: 0.071 s/step, memory in use (peak of the run) 44 MiB, process user 0.64 s, system 0.03 s, step-2 retries (phi, calls, fused, calls) ('0', '6', '0', '2')
N=1024: 0.123 s/step, memory in use (peak of the run) 69 MiB, process user 0.8 s, system 0.04 s, step-2 retries (phi, calls, fused, calls) ('0', '6', '0', '2')
N=2048: 0.240 s/step, memory in use (peak of the run) 121 MiB, process user 1.07 s, system 0.09 s, step-2 retries (phi, calls, fused, calls) ('0', '6', '0', '2')
N=4096: 0.522 s/step, memory in use (peak of the run) 228 MiB, process user 1.63 s, system 0.18 s, step-2 retries (phi, calls, fused, calls) ('0', '6', '0', '2')
N=8192: 1.064 s/step, memory in use (peak of the run) 446 MiB, process user 2.76 s, system 0.32 s, step-2 retries (phi, calls, fused, calls) ('0', '6', '0', '2')
N=16384: 2.223 s/step, memory in use (peak of the run) 891 MiB, process user 4.97 s, system 0.71 s, step-2 retries (phi, calls, fused, calls) ('0', '6', '0', '2')
N=32768: 5.231 s/step, memory in use (peak of the run) 1799 MiB, process user 9.4 s, system 2.86 s, step-2 retries (phi, calls, fused, calls) ('0', '6', '0', '2')
N=65536: 12.477 s/step, memory in use (peak of the run) 3656 MiB, process user 21.72 s, system 6.45 s, step-2 retries (phi, calls, fused, calls) ('0', '6', '0', '2')
N=131072: 30.522 s/step, memory in use (peak of the run) 7444 MiB, process user 45.76 s, system 19.68 s, step-2 retries (phi, calls, fused, calls) ('0', '6', '0', '2')
N=262144: 102.075 s/step, memory in use (peak of the run) 15162 MiB, process user 101.91 s, system 106.71 s, step-2 retries (phi, calls, fused, calls) ('0', '6', '0', '2')
N=524288: 207.698 s/step, memory in use (peak of the run) 30892 MiB, process user 219.87 s, system 203.95 s, step-2 retries (phi, calls, fused, calls) ('0', '6', '0', '2')

## width-check retries / calls, developed flow (R1S/ak_round: 24 akwp steps, Re=1000, from the prepared starts)

N=128 r=16: fused 0/48 (0%), phi 0/144 (0%)
N=128 r=24: fused 0/48 (0%), phi 0/144 (0%)
N=128 r=32: fused 0/48 (0%), phi 1/144 (1%)
N=128 r=48: fused 0/48 (0%), phi 66/144 (46%)
N=256 r=16: fused 0/48 (0%), phi 0/144 (0%)
N=256 r=24: fused 0/48 (0%), phi 0/144 (0%)
N=256 r=32: fused 0/48 (0%), phi 5/144 (3%)
N=256 r=48: fused 0/48 (0%), phi 111/144 (77%)

## width-check retries / calls over whole runs from rest, start-up included (R1M: 200 steps for N<=256, 60 above)

r=8 N=64: fused 0/400 (0%), phi 0/1200 (0%)
r=8 N=128: fused 0/400 (0%), phi 0/1200 (0%)
r=8 N=256: fused 0/400 (0%), phi 1/1200 (0%)
r=8 N=512: fused 0/120 (0%), phi 0/360 (0%)
r=8 N=1024: fused 0/120 (0%), phi 0/360 (0%)
r=8 N=2048: fused 0/120 (0%), phi 0/360 (0%)
r=8 N=4096: fused 0/120 (0%), phi 0/360 (0%)
r=16 N=64: fused 0/400 (0%), phi 0/1200 (0%)
r=16 N=128: fused 0/400 (0%), phi 2/1200 (0%)
r=16 N=256: fused 0/400 (0%), phi 1/1200 (0%)
r=16 N=512: fused 0/120 (0%), phi 2/360 (1%)
r=16 N=1024: fused 2/120 (2%), phi 2/360 (1%)
r=16 N=2048: fused 1/120 (1%), phi 2/360 (1%)
r=16 N=4096: fused 0/120 (0%), phi 3/360 (1%)
r=24 N=64: fused 0/400 (0%), phi 45/1200 (4%)
r=24 N=128: fused 4/400 (1%), phi 23/1200 (2%)
r=24 N=256: fused 10/400 (2%), phi 41/1200 (3%)
r=24 N=512: fused 8/120 (7%), phi 78/360 (22%)
r=24 N=1024: fused 3/120 (2%), phi 38/360 (11%)
r=24 N=2048: fused 2/120 (2%), phi 27/360 (8%)
r=24 N=4096: fused 6/120 (5%), phi 116/360 (32%)

## cost per unit simulated time (s), Re=1000, ms/step x N/0.3/1000

N=64: FOM 6.8 | DLRA r16 6.0 r24 17.6 | orthogonal r24 40.9 | FOM/DLRA r24 0.39
N=96: FOM 39.7 | DLRA r16 9.8 r24 28.6 | orthogonal r24 175.9 | FOM/DLRA r24 1.39
N=128: FOM 144.7 | DLRA r16 14.4 r24 38.7 | orthogonal r24 667.3 | FOM/DLRA r24 3.73
N=192: FOM 784.1 | DLRA r16 24.4 r24 65.8 | orthogonal r24 --- | FOM/DLRA r24 11.92
N=256: FOM 2625.3 | DLRA r16 36.8 r24 93.3 | orthogonal r24 --- | FOM/DLRA r24 28.15

## stage shares, r=16 (% of the profiled step)

N=64: convection at points and fibers 7%; selections, interpolatory assembly 13%; $\varphi$-sum rounding 25%; pressure correction 51%; transforms, sums, sources 3%; other 1%
N=128: convection at points and fibers 7%; selections, interpolatory assembly 12%; $\varphi$-sum rounding 24%; pressure correction 51%; transforms, sums, sources 4%; other 1%
N=256: convection at points and fibers 7%; selections, interpolatory assembly 11%; $\varphi$-sum rounding 24%; pressure correction 51%; transforms, sums, sources 6%; other 1%
N=512: convection at points and fibers 8%; selections, interpolatory assembly 10%; $\varphi$-sum rounding 22%; pressure correction 51%; transforms, sums, sources 8%; other 1%
N=1024: convection at points and fibers 8%; selections, interpolatory assembly 9%; $\varphi$-sum rounding 20%; pressure correction 51%; transforms, sums, sources 10%; other 2%
N=2048: convection at points and fibers 8%; selections, interpolatory assembly 8%; $\varphi$-sum rounding 19%; pressure correction 49%; transforms, sums, sources 14%; other 2%
N=4096: convection at points and fibers 9%; selections, interpolatory assembly 7%; $\varphi$-sum rounding 18%; pressure correction 47%; transforms, sums, sources 16%; other 2%

## local exponents d log(ms) / d log N

r=8: 64-128: 0.33, 128-256: 0.56, 256-512: 0.76, 512-1024: 0.92, 1024-2048: 1.05, 2048-4096: 1.04
r=16: 64-128: 0.24, 128-256: 0.38, 256-512: 0.64, 512-1024: 0.83, 1024-2048: 0.95, 2048-4096: 1.04
r=24: 64-128: 0.15, 128-256: 0.30, 256-512: 0.50, 512-1024: 0.59, 1024-2048: 0.80, 2048-4096: 0.99
