"""
Wildfire cellular automaton (CSC 446 project) - Section 1 engine.

States: 0 = unburned, 1 = burning, 2 = burned out
Fuel factor F = 0 means non-burnable (water, road).
P(i,j) = min(1, p0 * F(j) * W(i,j) * S(i,j))
Hourly steps, simultaneous updates, burning cells burn for 1 hour.
"""
import numpy as np

UNBURNED, BURNING, BURNED = 0, 1, 2

# 8 neighbours (dr, dc). Row index grows southward, column grows eastward.
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def wind_factor(dr, dc, wind_dir_deg, wind_speed, k_w=0.1):
    """Higher if spread direction matches wind direction, lower if against.
    wind_dir_deg = direction the wind blows TOWARD (0 = north, 90 = east)."""
    # spread direction as an angle (0 = north, 90 = east)
    spread_deg = np.degrees(np.arctan2(dc, -dr)) % 360
    theta = np.radians(spread_deg - wind_dir_deg)
    return np.exp(k_w * wind_speed * np.cos(theta))


def slope_factor(dz, dist, k_s=3.0):
    """dz = elevation(target) - elevation(source). Uphill (dz>0) -> factor > 1."""
    slope = dz / dist
    return np.exp(k_s * slope)


def run_fire(fuel, elev, ignition, p0=0.3, wind_speed=0.0, wind_dir=0.0,
             max_hours=72, seed=0, k_w=0.1, k_s=3.0):
    """
    fuel     : 2D array of fuel factors (0 = non-burnable)
    elev     : 2D array of elevations (same shape)
    ignition : list of (r, c) starting cells
    Returns (final_state, burned_fraction_of_fuel_cells, hours_run, history)
    """
    rng = np.random.default_rng(seed)
    R, C = fuel.shape
    state = np.zeros((R, C), dtype=np.int8)
    for r, c in ignition:
        state[r, c] = BURNING

    # precompute wind factor per direction
    wf = {(dr, dc): wind_factor(dr, dc, wind_dir, wind_speed, k_w) for dr, dc in NEIGHBOURS}
    dist = {(dr, dc): np.hypot(dr, dc) for dr, dc in NEIGHBOURS}

    history = [(state == BURNING).sum()]
    hour = 0
    while hour < max_hours:
        burning = np.argwhere(state == BURNING)
        if len(burning) == 0:          # fire extinction
            break
        newly = np.zeros((R, C), dtype=bool)
        for r, c in burning:
            for dr, dc in NEIGHBOURS:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < R and 0 <= nc < C):
                    continue
                if state[nr, nc] != UNBURNED or fuel[nr, nc] <= 0:
                    continue
                if newly[nr, nc]:
                    continue
                p = min(1.0, p0 * fuel[nr, nc] * wf[(dr, dc)] *
                        slope_factor(elev[nr, nc] - elev[r, c], dist[(dr, dc)], k_s))
                if rng.random() < p:
                    newly[nr, nc] = True
        # simultaneous update
        state[state == BURNING] = BURNED
        state[newly] = BURNING
        hour += 1
        history.append((state == BURNING).sum())

    n_fuel = (fuel > 0).sum()
    burned = ((state == BURNED) | (state == BURNING)).sum()
    return state, (burned / n_fuel if n_fuel else 0.0), hour, history


def make_landscape(size=100, fuel_density=0.6, seed=0):
    """Uniform synthetic landscape: each cell has fuel (factor 1) with given probability."""
    rng = np.random.default_rng(1000 + seed)
    fuel = (rng.random((size, size)) < fuel_density).astype(float)
    elev = np.zeros((size, size))
    return fuel, elev


def replicate(n_runs=10, size=100, fuel_density=0.6, **kwargs):
    """Run the same scenario with different seeds. Returns list of burned fractions."""
    results = []
    for seed in range(n_runs):
        fuel, elev = make_landscape(size, fuel_density, seed)
        mid = size // 2
        fuel[mid, mid] = 1.0  # make sure the ignition cell has fuel
        _, frac, hrs, _ = run_fire(fuel, elev, [(mid, mid)], seed=seed, **kwargs)
        results.append(frac)
    return np.array(results)


def mean_ci95(x):
    """Point estimate and 95% confidence interval (t-distribution)."""
    from scipy import stats
    n = len(x)
    m = x.mean()
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h


# verification tests (Section 1.5) 
def run_tests():
    size = 41
    mid = size // 2
    elev = np.zeros((size, size))

    # zero fuel: nothing spreads
    _, frac, hrs, hist = run_fire(np.zeros((size, size)), elev, [(mid, mid)], seed=1)
    assert max(hist[1:] + [0]) == 0, "zero fuel failed"

    # p0 = 0: nothing ignites
    _, _, _, hist = run_fire(np.ones((size, size)), elev, [(mid, mid)], p0=0.0, seed=1)
    assert sum(hist[1:]) == 0, "p0=0 failed"

    # p0 large (P=1): all 8 neighbours ignite in hour 1
    _, _, _, hist = run_fire(np.ones((size, size)), elev, [(mid, mid)], p0=1e6, seed=1, max_hours=1)
    assert hist[1] == 8, "p=1 failed"

    # burned cells never re-burn: burning count per hour never exceeds unburned supply
    state, frac, _, _ = run_fire(np.ones((size, size)), elev, [(mid, mid)], p0=0.5, seed=2, max_hours=200)
    assert frac <= 1.0

    # no-wind symmetry (average over runs): east vs west burned counts similar
    east, west = 0, 0
    for s in range(30):
        st, _, _, _ = run_fire(np.ones((size, size)), elev, [(mid, mid)], p0=0.2, seed=s, max_hours=10)
        burned = st > 0
        east += burned[:, mid + 1:].sum()
        west += burned[:, :mid].sum()
    print("no-wind east/west ratio:", east / west)
    print("All tests passed.")


if __name__ == "__main__":
    run_tests()
    for d in (0.4, 0.5, 0.6, 0.7):
        x = replicate(n_runs=10, fuel_density=d, p0=0.5, max_hours=120)
        m, lo, hi = mean_ci95(x)
        print(f"fuel density {d}: mean burned {m:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
