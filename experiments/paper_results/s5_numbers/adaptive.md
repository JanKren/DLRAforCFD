# Section 5.6 numbers (plot_s5_adaptive.py)

FOM Re=100 at T=10, tau=1e-4: u (13, 8, 12) v (16, 8, 14) w (15, 8, 11), v1/u1 1.23
FOM Re=400 at T=15, tau=1e-4: u (16, 10, 15) v (19, 10, 17) w (18, 10, 14), v1/u1 1.19
FOM Re=1000 at T=30, tau=1e-4: u (19, 12, 19) v (24, 12, 22) w (21, 12, 17), v1/u1 1.26

adapt_Re1000_tol1e-4_s42: final u (18, 8, 15) v (23, 14, 19) w (18, 10, 16), error 4.65e-03; spin-up (t<=0.625) mean u(9,4,8) v(18,8,15) w(12,6,9), max v1/u1 4.00, mean v1/u1 1.98; final window [24,30] mean u(19,8,15) v(23,14,19) w(18,10,16), v1/u1 1.21; max mode-1 ranks u 21 v 24 w 18
adapt_Re100_tol1e-4_s42: final u (13, 6, 12) v (17, 7, 13) w (14, 7, 12), error 1.27e-03; spin-up (t<=0.625) mean u(12,5,10) v(18,7,15) w(14,6,11), max v1/u1 5.00, mean v1/u1 1.52; final window [8,10] mean u(13,6,11) v(16,7,13) w(13,7,11), v1/u1 1.25; max mode-1 ranks u 14 v 19 w 15
adapt_Re100_tol1e-6_s42: final u (21, 10, 18) v (24, 13, 21) w (21, 11, 18), error 1.01e-05; spin-up (t<=0.625) mean u(19,8,16) v(24,11,21) w(20,10,17), max v1/u1 5.33, mean v1/u1 1.30; final window [8,10] mean u(21,10,18) v(24,13,21) w(21,11,18), v1/u1 1.17; max mode-1 ranks u 21 v 26 w 22
adapt_Re100_tol1e-8_s42: final u (30, 14, 29) v (34, 17, 33) w (32, 15, 30), error 1.04e-07; spin-up (t<=0.625) mean u(26,12,25) v(34,22,30) w(29,15,26), max v1/u1 4.50, mean v1/u1 1.28; final window [8,10] mean u(30,14,29) v(34,16,31) w(31,15,29), v1/u1 1.14; max mode-1 ranks u 32 v 41 w 34
adapt_Re400_tol1e-4_s123: final u (16, 7, 12) v (20, 11, 15) w (16, 8, 13), error 3.13e-03; spin-up (t<=0.625) mean u(10,4,9) v(17,8,13) w(12,6,9), max v1/u1 4.00, mean v1/u1 1.77; final window [12,15] mean u(16,7,12) v(19,11,15) w(15,8,13), v1/u1 1.23; max mode-1 ranks u 17 v 20 w 16
adapt_Re400_tol1e-4_s42: final u (16, 7, 12) v (20, 11, 15) w (16, 8, 13), error 4.01e-03; spin-up (t<=0.625) mean u(10,4,8) v(18,8,13) w(12,6,9), max v1/u1 4.00, mean v1/u1 1.85; final window [12,15] mean u(16,7,12) v(19,10,15) w(16,8,13), v1/u1 1.22; max mode-1 ranks u 17 v 20 w 16
adapt_Re400_tol1e-4_s7: final u (16, 7, 13) v (19, 10, 14) w (15, 8, 13), error 3.87e-03; spin-up (t<=0.625) mean u(10,4,8) v(18,8,13) w(12,6,9), max v1/u1 4.00, mean v1/u1 1.85; final window [12,15] mean u(16,7,13) v(19,10,15) w(15,8,13), v1/u1 1.21; max mode-1 ranks u 16 v 20 w 16

Oscillating lid N=64 Re=100 Tp=1: period mean of |d| / period peak |u_FOM|, periods 1-5

r=8: 5.44e-03 1.01e-02 7.46e-03 8.76e-03 2.02e-02
r=12: 5.40e-04 1.01e-03 8.68e-04 9.90e-04 7.91e-04
r=16: 5.14e-05 7.89e-05 9.49e-05 7.90e-05 7.66e-05
r=24: 2.66e-07 4.41e-07 4.48e-07 3.62e-07 4.77e-07
