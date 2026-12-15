# Albensoeder & Kuhlmann (2005) reference data

Source:
> S. Albensoeder and H. C. Kuhlmann,
> *Accurate three-dimensional lid-driven cavity flow*,
> J. Comput. Phys. **206** (2005) 536–558.
> [DOI:10.1016/j.jcp.2004.12.024](https://doi.org/10.1016/j.jcp.2004.12.024)

The two CSVs are transcriptions of Tables 5 and 6 of the paper:

* `albensoeder2005_table5_x_axis.csv` — values along the line $y=z=0$,
  varying $x$.  Columns: $v(x,0,0)/\mathrm{Re}$ and $p(x,0,0)/\mathrm{Re}^2$
  for five cases (rigid end-walls with $\Lambda \in \{1,2,3\}$, periodic
  end-walls with $\Lambda=1$ at two sample planes $z_0=0$ and $z_1$).
* `albensoeder2005_table6_y_axis.csv` — values along the line $x=z=0$,
  varying $y$.  Columns: $u(0,y,0)/\mathrm{Re}$ and $p(0,y,0)/\mathrm{Re}^2$
  for the same five cases.

All data are at $\mathrm{Re}=1000$, $\Gamma=1$ (cubic cavity).
The cavity is on $[-1/2, 1/2]^3$; the lid is at $x=-1/2$ and moves in the
$+y$ direction with the speed that defines $\mathrm{Re}=U_{\rm lid} L /
\nu$.

## Coordinate / convention mapping to this paper

This paper uses a different cavity orientation: the cube is on $[0,1]^3$,
the lid is at $z=1$ moving in the $+x$ direction at unit speed
($U_{\rm lid}=1$, $\mathrm{Re}=1/\nu$).  Mapping AK → ours for the cubic
$\Lambda=1$ rigid-end-walls case (the relevant one):

| AK axis | role | our axis | coordinate | velocity |
|---|---|---|---|---|
| $x$ | lid-normal | $z$ | $\mathrm{our}\_z = \tfrac{1}{2} - \mathrm{AK}\_x$ | $\mathrm{our}\_w = -\,\mathrm{AK}\_u$ |
| $y$ | lid-tangent | $x$ | $\mathrm{our}\_x = \mathrm{AK}\_y + \tfrac{1}{2}$ | $\mathrm{our}\_u = +\,\mathrm{AK}\_v$ |
| $z$ | spanwise | $y$ | $\mathrm{our}\_y = \tfrac{1}{2} - \mathrm{AK}\_z$ | $\mathrm{our}\_v = -\,\mathrm{AK}\_w$ |

**The signs are not all $+$.**  Two of the three axes reverse, and a
component along a reversed axis reverses with it:

* The lid-normal axis must reverse, because AK's lid sits at
  $\mathrm{AK}\_x = -\tfrac{1}{2}$ and ours at $z=1$; hence the minus on
  $\mathrm{our}\_w$.
* The lid-tangent axis does **not** reverse: AK's lid moves in $+y$ and
  ours in $+x$, so the two tangential directions are aligned by
  construction and $\mathrm{our}\_u = +\,\mathrm{AK}\_v$.
* The spanwise axis must then also reverse.  Reversing one axis alone is a
  reflection, which would give the mirror-image (physically wrong) flow;
  reversing a second one restores a proper rotation
  ($\det = +1$).  Hence the minus on $\mathrm{our}\_v$.

Consequently AK Table 5 (varying $x$) → our $u(z)$ along
$x=y=\tfrac{1}{2}$ with **no** sign change, and AK Table 6 (varying $y$)
→ our $w(x)$ along $y=z=\tfrac{1}{2}$ with a **sign flip**.

The signs are confirmed numerically against the $N=128$ FOM field at
$\mathrm{Re}=1000$: $\mathrm{our}\_u = +\,\mathrm{AK}\_v$ agrees to 1.5%
in relative $L_2$ (199% with the opposite sign) and
$\mathrm{our}\_w = -\,\mathrm{AK}\_u$ to 3.4% (197% with the opposite
sign).  This convention is what `analyze_track_a.py` (`load_ak`) and
`plot_paper_figures.py` (`_read_ak_reference`) implement; earlier
revisions of this README omitted the sign flip.

### No factor of Re in our comparison

The tabulated columns are the *already normalised* quantities
$v/\mathrm{Re}$, $u/\mathrm{Re}$ and $p/\mathrm{Re}^2$, and in the
non-dimensional units used throughout this paper ($U_{\rm lid}=1$, $L=1$)
they **are** our velocities and pressures directly — AK's lid row is
exactly $1.0$, matching our $U_{\rm lid}=1$.  Compare the CSV columns
with our fields as they stand; multiplying by $\mathrm{Re}$ would be
wrong here.  (The factors $\mathrm{Re}$ and $\mathrm{Re}^2$ recover AK's
own dimensional scaling, which we never use.)

## Reference plot

`ak2005_reference_plot.py` (provided alongside the data) reproduces the
four-panel figure of velocity and pressure on the centerlines, showing
all five cases.  Run with `python3 ak2005_reference_plot.py`.

## How this is used in the manuscript

The paper integrates these data into the centerline overlay for the
3D cubic cavity at $\mathrm{Re}=1000$ in Section~5.3 (higher Reynolds
numbers).  The overlay provides the absolute external validation that
referee item M1 asked for: `fig_centerline_re1000_ak` in
`experiments/paper_results/plot_paper_figures.py` draws our FOM
centerlines for $N=64/96/128$ against these tables and reports the
relative $L_2$ disagreement, which falls 5.6% → 2.7% → 1.5% in $u(z)$
and 11.0% → 5.5% → 3.4% in $w(x)$, i.e. at close to second order.
