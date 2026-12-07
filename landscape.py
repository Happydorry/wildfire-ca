"""
Landscape and inputs for the wildfire CA (CSC 446 project) - Mika.

Every builder returns (fuel, elev), ready to pass straight to
wildfire_ca.run_fire(fuel, elev, ignition, ...).

  fuel : 2D float array of fuel factors. 0 = cannot burn (water, rock),
         1 = normal fuel, other values = more / less flammable fuel types.
  elev : 2D array of elevation in CELL UNITS (metres / cell size in metres).
         The engine computes slope as (elevation difference / distance in cells),
         so elevation must be in the same unit as the cell spacing.

Fuel breaks use "Option A": a break is a strip of REDUCED fuel (e.g. 0.1,
cleared ground) rather than zero fuel. Because the engine only spreads to
adjacent cells, a zero-fuel break would stop every fire regardless of width.
"""
import numpy as np

from wildfire_ca import run_fire, BURNED, BURNING

# Fuel factors for the optional mixed-fuel landscape (relative flammability).
FUEL_TYPES = {"none": 0.0, "forest": 0.7, "shrub": 1.0, "grass": 1.5}


# landscapes
def uniform_landscape(size=100, density=0.6, seed=0):
    """Random fuel: each cell has fuel (factor 1) with probability `density`.
    Flat ground. Use this for RQ1 (critical fuel density)."""
    rng = np.random.default_rng(1000 + seed)
    fuel = (rng.random((size, size)) < density).astype(float)
    elev = np.zeros((size, size))
    return fuel, elev


def full_fuel_landscape(size=100):
    """Every cell is normal fuel, flat ground. A clean base for RQ2 so that
    only the break width changes between scenarios."""
    return np.ones((size, size)), np.zeros((size, size))


def fuel_types_landscape(size=100, proportions=None, patch_size=5, seed=0):
    """Patchy mix of fuel types (optional extension).

    proportions : dict like {"grass": 0.3, "shrub": 0.4, "forest": 0.2, "none": 0.1}
    patch_size  : side length (in cells) of each uniform patch; bigger = patchier.
    """
    if proportions is None:
        proportions = {"grass": 0.3, "shrub": 0.4, "forest": 0.2, "none": 0.1}
    rng = np.random.default_rng(2000 + seed)
    names = list(proportions)
    probs = np.array([proportions[n] for n in names], dtype=float)
    probs /= probs.sum()
    n_patches = -(-size // patch_size)  # ceiling division
    patch_idx = rng.choice(len(names), size=(n_patches, n_patches), p=probs)
    coarse = np.vectorize(lambda i: FUEL_TYPES[names[i]])(patch_idx)
    fuel = np.kron(coarse, np.ones((patch_size, patch_size)))[:size, :size]
    elev = np.zeros((size, size))
    return fuel.astype(float), elev


# fuel breaks
def add_fuel_break(fuel, col, width, value=0.1):
    """Return a copy of `fuel` with a vertical break covering columns
    col .. col+width-1, set to fuel factor `value`.
    value=0.1 -> cleared ground (Option A, fire can occasionally creep through)
    value=0.0 -> road / river (fire never crosses in this engine)."""
    out = fuel.copy()
    out[:, col:col + width] = value
    return out


def crossed_break(state, col, width):
    """True if any cell on the far (east) side of the break burned."""
    far = state[:, col + width:]
    return bool(((far == BURNED) | (far == BURNING)).any())


# terrain
def synthetic_hill(size=100, height_m=300.0, cell_size_m=30.0, centre=None, spread=None):
    """Gaussian hill. Returns elevation in cell units."""
    if centre is None:
        centre = (size / 2, size / 2)
    if spread is None:
        spread = size / 5
    r, c = np.mgrid[0:size, 0:size]
    d2 = (r - centre[0]) ** 2 + (c - centre[1]) ** 2
    elev_m = height_m * np.exp(-d2 / (2 * spread ** 2))
    return elev_m / cell_size_m


def dem_to_elev(path, size=100, row_off=0, col_off=0):
    """Read a size x size window from a DEM GeoTIFF and convert metres to
    cell units using the raster's own pixel size. Needs rasterio
    (pip install rasterio). Assumes a projected CRS in metres (e.g. UTM),
    not lat/lon degrees - reproject first if needed."""
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(path) as src:
        elev_m = src.read(1, window=Window(col_off, row_off, size, size)).astype(float)
        cell_size_m = abs(src.res[0])
        nodata = src.nodata
    if nodata is not None:
        elev_m[elev_m == nodata] = np.nan
    if np.isnan(elev_m).any():
        elev_m = np.where(np.isnan(elev_m), np.nanmean(elev_m), elev_m)
    return elev_m / cell_size_m


# experiments
def burn_probability(fuel, elev, ignition, n_runs=100, **kwargs):
    """Run the same landscape n_runs times (fire seeds 0..n_runs-1) and
    return a map of the fraction of runs in which each cell burned."""
    count = np.zeros(fuel.shape)
    for s in range(n_runs):
        state, _, _, _ = run_fire(fuel, elev, ignition, seed=s, **kwargs)
        count += (state > 0)
    return count / n_runs


def break_crossing_probability(width, size=60, break_col=30, break_value=0.1,
                               n_runs=100, **kwargs):
    """RQ2 helper. Full-fuel flat landscape, break at `break_col`, fire lit
    along the whole west edge. Returns the fraction of runs that crossed.
    The same fire seeds are used for every width (common random numbers),
    so widths can be compared fairly."""
    fuel, elev = full_fuel_landscape(size)
    fuel = add_fuel_break(fuel, break_col, width, break_value)
    ignition = [(r, 0) for r in range(size)]
    kwargs.setdefault("max_hours", 120)
    crossed = 0
    for s in range(n_runs):
        state, _, _, _ = run_fire(fuel, elev, ignition, seed=s, **kwargs)
        crossed += crossed_break(state, break_col, width)
    return crossed / n_runs


# plotting
def plot_fuel(fuel, ax=None, title="Fuel factor"):
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    im = ax.imshow(fuel, cmap="YlGn", vmin=0)
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046)
    return ax


def plot_state(state, ax=None, title="Final state"):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    ax = ax or plt.gca()
    cmap = ListedColormap(["#d9ead3", "#e8590c", "#343a40"])  # unburned, burning, burned
    ax.imshow(state, cmap=cmap, vmin=0, vmax=2)
    ax.set_title(title)
    return ax


def plot_burn_probability(prob, ax=None, title="Burn probability"):
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    im = ax.imshow(prob, cmap="inferno", vmin=0, vmax=1)
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, label="fraction of runs burned")
    return ax


def _state_rgb(state, fuel):
    """Colour each cell: non-fuel / reduced-fuel break / unburned / burning / burned."""
    colours = {
        "nonfuel": (0.55, 0.75, 0.95),   # water / rock (fuel = 0)
        "break":   (0.93, 0.87, 0.62),   # reduced-fuel break (0 < fuel < 0.5)
        "unburned": (0.30, 0.60, 0.30),
        "burning": (0.91, 0.35, 0.05),
        "burned":  (0.20, 0.20, 0.22),
    }
    rgb = np.zeros(state.shape + (3,))
    rgb[:] = colours["unburned"]
    if fuel is not None:
        rgb[fuel == 0] = colours["nonfuel"]
        rgb[(fuel > 0) & (fuel < 0.5) & (state == 0)] = colours["break"]
    rgb[state == BURNING] = colours["burning"]
    rgb[state == BURNED] = colours["burned"]
    return rgb, colours


def plot_final_state_map(state, fuel=None, ignition=None, ax=None, title="Final state",
                         info=None, legend=True):
    """Final burned map with a legend. `info` is an optional text line shown
    under the title (e.g. burned fraction and hours)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    ax = ax or plt.gca()
    rgb, colours = _state_rgb(state, fuel)
    ax.imshow(rgb, interpolation="nearest")
    if ignition:
        rs, cs = zip(*ignition)
        ax.scatter(cs, rs, marker="*", s=60 if len(ignition) == 1 else 6,
                   c="red", edgecolors="white", linewidths=0.4, zorder=3)
    ax.set_title(title if info is None else f"{title}\n{info}", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    if legend:
        labels = [("unburned", "Unburned fuel"), ("burned", "Burned"),
                  ("burning", "Still burning"), ("break", "Fuel break"),
                  ("nonfuel", "Non-burnable")]
        ax.legend(handles=[Patch(color=colours[k], label=l) for k, l in labels],
                  loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
    return ax


def save_final_state_map(fuel, elev, ignition, path="final_state.png", seed=0,
                         title="Final state", **kwargs):
    """Run the engine once and save the final state map as a PNG.
    kwargs are passed to run_fire (p0, wind_speed, wind_dir, max_hours, ...).
    Returns the final state array."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    state, frac, hours, _ = run_fire(fuel, elev, ignition, seed=seed, **kwargs)
    status = "still burning" if (state == BURNING).any() else "went out"
    fig, ax = plt.subplots(figsize=(6.5, 5))
    plot_final_state_map(state, fuel, ignition, ax=ax, title=title,
                         info=f"{frac:.1%} of fuel burned, {hours} h, {status}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return state


def initial_state(fuel, ignition):
    """State grid at hour 0: everything unburned except the ignition cells."""
    state = np.zeros(fuel.shape, dtype=np.int8)
    for r, c in ignition:
        state[r, c] = BURNING
    return state


def save_initial_state_map(fuel, elev, ignition, path="initial_state.png",
                           title="Initial state (hour 0)"):
    """Save the landscape before the fire: fuel, breaks, non-burnable cells
    and the ignition point(s). No engine run needed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 5))
    frac_fuel = (fuel > 0).mean()
    plot_final_state_map(initial_state(fuel, ignition), fuel, ignition, ax=ax, title=title,
                         info=f"{frac_fuel:.0%} of cells have fuel, {len(ignition)} ignition cell(s)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_before_after_map(fuel, elev, ignition, path="before_after.png", seed=0,
                          title="", **kwargs):
    """Initial state and final state side by side for one run.
    kwargs go to run_fire. Returns the final state array."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    state, frac, hours, _ = run_fire(fuel, elev, ignition, seed=seed, **kwargs)
    status = "still burning" if (state == BURNING).any() else "went out"
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    plot_final_state_map(initial_state(fuel, ignition), fuel, ignition, ax=axes[0],
                         title="Initial state (hour 0)", legend=False)
    plot_final_state_map(state, fuel, ignition, ax=axes[1], title=f"Final state (hour {hours})",
                         info=f"{frac:.1%} of fuel burned, {status}")
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return state


def save_final_state_grid(scenarios, fuel_fn, path="final_states.png", seed=0, ncols=None):
    """Run several scenarios and save their final state maps side by side.
    scenarios : list of (label, landscape_args, run_kwargs) tuples
    fuel_fn   : function(**landscape_args) -> (fuel, elev, ignition)
    The same fire seed is used for every panel so they are directly comparable.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(scenarios)
    ncols = ncols or min(n, 4)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols + 1.5, 3.4 * nrows), squeeze=False)
    for ax, (label, land_args, run_kwargs) in zip(axes.flat, scenarios):
        fuel, elev, ignition = fuel_fn(**land_args)
        state, frac, hours, _ = run_fire(fuel, elev, ignition, seed=seed, **run_kwargs)
        plot_final_state_map(state, fuel, ignition, ax=ax, title=label,
                             info=f"{frac:.0%} burned, {hours} h", legend=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    from matplotlib.patches import Patch
    _, colours = _state_rgb(np.zeros((1, 1), dtype=int), None)
    labels = [("unburned", "Unburned fuel"), ("burned", "Burned"), ("burning", "Still burning"),
              ("break", "Fuel break"), ("nonfuel", "Non-burnable")]
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(handles=[Patch(color=colours[k], label=l) for k, l in labels],
               loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def rq2_setup(size=60, break_col=30, width=3, break_value=0.1):
    """Landscape + ignition used for RQ2 maps (fire lit along the west edge)."""
    fuel, elev = full_fuel_landscape(size)
    if width > 0:
        fuel = add_fuel_break(fuel, break_col, width, break_value)
    return fuel, elev, [(r, 0) for r in range(size)]


def rq1_setup(size=100, density=0.6, seed=0):
    """Landscape + ignition used for RQ1 maps (fire lit in the centre)."""
    fuel, elev = uniform_landscape(size, density, seed)
    mid = size // 2
    fuel[mid, mid] = 1.0
    return fuel, elev, [(mid, mid)]


# checks
def run_checks():
    # density check
    fuel, elev = uniform_landscape(200, 0.6, seed=1)
    assert abs(fuel.mean() - 0.6) < 0.02, "density off"
    # break placement
    f = add_fuel_break(np.ones((10, 10)), col=4, width=3, value=0.1)
    assert (f[:, 4:7] == 0.1).all() and (f[:, :4] == 1).all() and (f[:, 7:] == 1).all()
    # zero-value break never crossed (engine has no spotting)
    assert break_crossing_probability(1, break_value=0.0, n_runs=20, p0=1e6) == 0.0
    # hill: elevation in cell units, peak in the middle
    h = synthetic_hill(50, height_m=300, cell_size_m=30)
    assert np.isclose(h.max(), 10.0, atol=0.1) and h.argmax() == np.ravel_multi_index((25, 25), h.shape)
    # mixed fuel uses only known factors
    f, _ = fuel_types_landscape(50, seed=0)
    assert set(np.unique(f)) <= set(FUEL_TYPES.values())
    print("Landscape checks passed.")


if __name__ == "__main__":
    run_checks()
    print("\nRQ2 demo: P(fire crosses reduced-fuel break, value=0.1), p0=0.5, 100 runs")
    for ws in (0, 5, 10):
        row = [break_crossing_probability(w, p0=0.5, wind_speed=ws, wind_dir=90)
               for w in (1, 2, 3, 4, 6)]
        print(f"wind {ws:>2} toward east | widths 1,2,3,4,6 -> " +
              "  ".join(f"{p:.2f}" for p in row))

    # ---- final state maps (saved as PNGs) ----
    save_final_state_map(*rq2_setup(width=3), path="final_state_rq2_example.png",
                         title="RQ2 example: 3-cell break, wind 5 east",
                         p0=0.5, wind_speed=5, wind_dir=90, max_hours=120)

    save_final_state_grid(
        [(f"Density {d}", {"density": d}, {"p0": 0.5, "max_hours": 120})
         for d in (0.50, 0.60, 0.65, 0.70, 0.80, 0.90)],
        rq1_setup, path="final_states_rq1_density.png", ncols=3)

    save_final_state_grid(
        [(f"Width {w}, wind {ws}", {"width": w},
          {"p0": 0.5, "wind_speed": ws, "wind_dir": 90, "max_hours": 120})
         for ws in (0, 10) for w in (1, 3, 6)],
        rq2_setup, path="final_states_rq2_breaks.png", ncols=3)
    save_before_after_map(*rq2_setup(width=3), path="before_after_rq2.png",
                          title="RQ2: 3-cell break, wind 5 east",
                          p0=0.5, wind_speed=5, wind_dir=90, max_hours=120)
    save_before_after_map(*rq1_setup(density=0.65), path="before_after_rq1.png",
                          title="RQ1: fuel density 0.65", p0=0.5, max_hours=120)
    print("\nSaved final_state_rq2_example.png, final_states_rq1_density.png, "
          "final_states_rq2_breaks.png, before_after_rq2.png, before_after_rq1.png")