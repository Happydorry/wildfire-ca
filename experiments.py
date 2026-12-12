"""
Wildfire experiments (CSC 446 project) - Section 3 analysis.

"""
# Imports
from wildfire_ca import run_fire, BURNING, BURNED 
from landscape import rq1_setup, rq2_setup, crossed_break
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Constants 
EDGE_REACHED, BURNED_CELL, BURNED_FRACTION = 0, 1, 2
SEEDS = 100
MAX_HOUR = 120

def reached_edge(state):
  """
  Helper function for RQ1 runs.

  Parameter:
  - state: The final state (2d array) of our grid cell after it has met the end condition
  (i = rows, j = columns)

  Return:
  - a tuple containing a boolean, and numeric value: 
    - reached: a boolean indicating whether any of the boundary cells burned
    - num_burned: the total amount of cells that burned
  """
  rows, columns = state.shape
  reached = False
  num_burned = 0

  # The northern edges (i = 0)
  for j in range(columns):
    if (state[0, j] == BURNED or state[0, j] == BURNING):
      reached = True
      num_burned += 1

  # The western edges (j = 0)
  for i in range(1, rows):
    if (state[i, 0] == BURNED or state[i, 0] == BURNING):
      reached = True
      num_burned += 1

  # The eastern edges (j = n)
  for i in range(1, rows):
    if (state[i, columns-1] == BURNED or state[i, columns-1] == BURNING):
      reached = True
      num_burned += 1

  # The southern edges (i = n)
  for j in range(1, columns-1):
    if (state[rows-1, j] == BURNED or state[rows-1, j] == BURNING):
      reached = True
      num_burned += 1

  return (reached, num_burned)

def rq1_sweep():
  """
  Creating [45] scenario for each RQ1 simulation, with varying fuel density, wind speed, and seed
  across [100] seeds. So in total [13*5*100] = 6500 runs

  Return:
  - A dictionay containing results from all of our runs: result_dict[key] = value
    - key = current fuel density value, current wind speed value, seed for the run
    - value = edge reached boolean, number of edges burned, percentage of total fuel cells that burned, and hours run 
  """
  # Recording dictionary: my_dict["key"] = "value"
  result_dict = {}
  cur_p0 = 0.5

  # System variables
  lo_density = np.round(np.arange(0.3, 0.901, 0.05), 3) # 13 values
  lo_windspeed = [0.0, 2.5, 5.0, 7.5, 10] # 5 values for wind speeds

  # Grid values
  grid_size = 100 
  # elev = np.zeros((grid_size, grid_size))
  # ignition = [(grid_size/2, grid_size/2)]

  # Setting up the grid cell per each seed run
  for seed in range(SEEDS):
    for cur_density in lo_density:
      for cur_wind in lo_windspeed:
        # Setting up the grid 
        cur_fuel, cur_elev, cur_ignition = rq1_setup(grid_size, cur_density, seed)

        # Simulating the fire in the grid and recording desired values
        final_state, burned_fractions, hours_run, _ = run_fire(fuel = cur_fuel, elev = cur_elev, ignition = cur_ignition, p0 = cur_p0,
                                                               wind_speed = cur_wind, max_hours = MAX_HOUR, seed = seed)

        edge_reached, edges_burned = reached_edge(final_state) 

        result_dict[(cur_density, cur_wind, seed)] = (edge_reached, edges_burned, burned_fractions, hours_run)
  
  return result_dict

def rq1_csv(rq1_dict):
  """
  Saving each run for RQ1 into a CSV file 

  Parameter:
  - rq1_dict: the dictionary containing all the values we obtained from the rq1 sweep function

  Return:
  - csv_file: a csv file recording of all the stats from the dictionary
  """

  # Writing all the values from the dictionary to a csv file
  # Unpacking the (cur_density, cur_wind, seed) keys and (edge_reached, edges_burned, burned_fractions) values 
  rows = [(*key, *val) for key, val in rq1_dict.items()]

  df = pd.DataFrame(
      rows,
      columns = [
          "fuel_density",
          "wind_speed",
          "seed",
          "edge_reached",
          "edges_burned",
          "burned_fractions",
          "hours_run"
      ]
  )

  # Saving the csv to storage
  df.to_csv("rq1_results.csv", index = False)

  # Returning the df, and densities that reached the 50% threshold
  return df

def wilson_ci95(k, n, z = 1.96):
  """
  The Wilson confidence interval is to ensure that the percentage of a specific 
  run reaching the edge would be inside the [0, 1] bound.

  Parameter:
  - k: number of runs (out of n) where we reached the edge of the grid cell
  - n: total number of runs for a specific (fuel_density, wind_speed) scenario
  - z: standard normal critical value

  Return:
  - p: sample proportion of runs that reached the edge
  - The low and high probability that this run would reach the edge
  """
  p = k/n
  denom = 1.0 + (z**2) / n
  center = (p + (z**2) / (2.0 * n)) / denom
  half = (z * np.sqrt((p * (1.0-p)) / n + (z**2) / (4.0 * n**2))) / denom
  return p, max(0.0, min(p, center - half)), min(1.0, max(p, center + half))

def analyze_rq1(rq1_df, plot_path="fig1_rq1_edge_prob.png"):
  """
  Aggregate RQ1 simulation runs by (fuel_density, wind_speed), compute Wilson
  95% confidence interval for edge-reach probability, identify the 50% critical 
  fuel density for each wind speed, and save a summary plot

  Parameter:
  - rq1_df: the rq1 pandas dataframe containing all the values we obtained from the rq1 sweep function
  - plot_path: Output filename for the RQ1 probability curve figure

  Return:
  - summary_df: Aggregated Dataframe with p_edge, Wilson 95% CI, and mean metrics
  - threshold_50: Dictionary mapping wind_speed to -> interpolated 50% critical fuel density
  """
  # Grouping the raw df into values we need
  summary_df = (
      rq1_df.groupby(["wind_speed", "fuel_density"], as_index = False)
      .agg(
          k = ("edge_reached", "sum"), # Total number of times the grid edge was reached throughout all the runs
          n = ("edge_reached", "count"), # Total amount of runs 
          mean_burned_fraction = ("burned_fractions", "mean"),
          mean_hours = ("hours_run", "mean")
      )
      .sort_values(by = ["wind_speed", "fuel_density"])
  )

  # Getting the Wilson 95% confidence interval
  ci_results = [wilson_ci95(int(k), int(n)) for k, n in zip(summary_df["k"], summary_df["n"])]
  summary_df["p_edge"] = [r[0] for r in ci_results]
  summary_df["ci95_low"] = [r[1] for r in ci_results]
  summary_df["ci95_hi"] = [r[2] for r in ci_results]

  # Find the 50% critical density per wind speed (with linear interpolation)
  thresholds_50 = {}
  for ws, sub in summary_df.groupby("wind_speed", sort = True):
    sub = sub.sort_values("fuel_density").reset_index(drop = True) 
    d_50 = None
    for i in range(len(sub)):
      if sub.loc[i, "p_edge"] >= 0.5: # If the fuel density at that windspeed makes the grid cell fire reach the edge for 50%
        if i > 0 and sub.loc[i-1, "p_edge"] < 0.5: # linear interpolation if the precedding fuel_density did not cross the threshold
          d1, p1 = sub.loc[i-1, "fuel_density"], sub.loc[i-1, "p_edge"]
          d2, p2 = sub.loc[i, "fuel_density"], sub.loc[i, "p_edge"]
          d_50 = round(float(d1 + (0.5 - p1) / (p2 - p1) * (d2 - d1)), 4)
        else:
          d_50 = float(sub.loc[i, "fuel_density"])
        break
    thresholds_50[float(ws)] = d_50 # The fuel density threshold at that windspeed that led to grid cell fire reaching the edge >= 50% (can be None)

  # Plotting P(edge_reached) vs fuel_density across wind speeds
  fig, ax = plt.subplots(figsize = (7.5, 4.8))
  for ws, sub in summary_df.groupby("wind_speed", sort = True):
    ax.errorbar(
        sub["fuel_density"],
        sub["p_edge"],
        yerr = [sub["p_edge"] - sub["ci95_low"], sub["ci95_hi"] - sub["p_edge"]],
        marker = "o",
        capsize = 3,
        label = f"Windspeed = {ws}"
    ) 

  ax.axhline(0.5, color = "black", linestyle = "--", linewidth = 1, label = "50% Threshold")
  ax.set_xlabel("Fuel Density")
  ax.set_ylabel("Probability of reaching grid edge")
  ax.set_ylim(-0.03, 1.03)
  ax.set_title("RQ1: Edge-Reach Probability vs Fuel Density (Wilson 95% CI)")
  ax.legend(title = "Windspeed", frameon = False)
  ax.grid(alpha = 0.25)
  fig.tight_layout()
  fig.savefig(plot_path, dpi = 150)
  plt.close(fig)
  
  summary_df.to_csv("rq1_summary.csv", index = False)
  return summary_df, thresholds_50

# ================================================================== #
# ========================== End of RQ1 ============================ #
# ================================================================== #

# Start of RQ2 Analysis

def rq2_sweep():
  """
  Creating [5000] scenario for each RQ2 simulation, with varying break width, wind speed, and seed
  across [100] seeds. So in total [15*5*100] = [7500] runs

  Return:
  - A dictionay containing results from all of our runs: result_dict[key] = value
    - key = current fuel break value, current wind speed value, seed for the run
    - value = fuel break crossed boolean, percentage of total fuel cells that burned, and hours run 
  """
  # Recording dictionary: my_dict["key"] = "value"
  result_dict = {}
  fire_crossed = None
  cur_p0 = 0.5
  east_wind = 90 # Value for wind direction since the fires start out on the western edges

  # System variables
  break_widths =  np.round(np.arange(0, 16, 1)) # 15 values
  lo_windspeed = [0.0, 2.5, 5.0, 7.5, 10] # 5 values for wind speeds

  # Grid values
  grid_size = 100 
  break_col = grid_size // 2

  # Setting up the grid cell per each seed run
  for seed in range(SEEDS):
    for cur_width in break_widths:
      for cur_wind in lo_windspeed:
        # Setting up the grid 
        cur_fuel, cur_elev, cur_ignition = rq2_setup(grid_size, break_col= break_col, width = int(cur_width))

        # Simulating the fire in the grid and recording desired values
        final_state, burned_fractions, hours_run, _ = run_fire(fuel = cur_fuel, elev = cur_elev, ignition = cur_ignition, 
                                                               p0 = cur_p0, wind_speed = cur_wind, wind_dir = east_wind, max_hours = MAX_HOUR, seed = seed)
        fire_crossed = crossed_break(final_state, col = break_col, width = int(cur_width))

        result_dict[cur_width, cur_wind, seed] = (fire_crossed, burned_fractions, hours_run)

  return result_dict

def rq2_csv(rq2_dict):
  """
  Saving each run for RQ2 into a CSV file 

  Parameter:
  - rq2_dict: the dictionary containing all the values we obtained from the rq2 sweep function

  Return:
  - csv_file: a csv file recording of all the stats from the dictionary
  """

  # Writing all the values from the dictionary to a csv file
  # Unpacking the (cur_density, cur_wind, seed) keys and (edge_reached, edges_burned, burned_fractions) values 
  rows = [(*key, *val) for key, val in rq2_dict.items()]

  df = pd.DataFrame(
      rows,
      columns = [
          "current_width",
          "wind_speed",
          "seed",
          "fire_crossed_break",
          "burned_fractions",
          "hours_run"
      ]
  )

  # Saving the csv to storage
  df.to_csv("rq2_results.csv", index = False)

  # Returning the df, and densities that reached the 50% threshold
  return df

def smallest_safe_width(sub, column, limit = 0.05):
  """
  Smallest whole break width where column is at most limit, for that width
  and for every wider width tested. Returns None if no tested width works.
  """
  ok = (sub[column] <= limit).to_numpy()
  for i in range(len(sub)):
    if ok[i:].all():
      return int(sub.loc[i, "current_width"])
  return None

def analyze_rq2(rq2_df, plot_path = "fig2_rq2_fire_cross.png"):
  """
  Aggregate RQ2 simulation runs by (current_width, wind_speed), compute Wilson
  95% confidence interval for fire break crossing probability, identify the 
  width needed for the fuel break, and save a plot

  Parameter:
  - rq2_df: the rq2 pandas dataframe containing all the values we obtained from the rq2 sweep function
  - plot_path: Output filename for the RQ2 probability curve figure

  Return:
  - summary2_df: Aggregated Dataframe with p_cross, Wilson 95% CI, and mean metrics
  - cross_probs: Dictionary mapping wind_speed to -> critical width needed for fire to not cross
  """
  # Grouping the raw df into values we need
  summary2_df = (
      rq2_df.groupby(["wind_speed", "current_width"], as_index = False)
      .agg(
          k = ("fire_crossed_break", "sum"), # Total number of seeds that crossed the break
          n = ("fire_crossed_break", "count"), # Total amount of seeds in that scenario
          mean_burned_fraction = ("burned_fractions", "mean"),
          mean_hours = ("hours_run", "mean")
      )
      .sort_values(by = ["wind_speed", "current_width"])
  )

  # Getting the Wilson 95% confidence interval
  ci_results = [wilson_ci95(int(k), int(n)) for k, n in zip(summary2_df["k"], summary2_df["n"])]
  summary2_df["p_cross"] = [r[0] for r in ci_results]
  summary2_df["ci95_low"] = [r[1] for r in ci_results]
  summary2_df["ci95_hi"] = [r[2] for r in ci_results] 

  # Find the 50% critical density per wind speed (with linear interpolation)
  cross_probs = {}
  # for ws, sub in summary2_df.groupby("wind_speed", sort = True):
  #   sub = sub.sort_values("current_width").reset_index(drop = True) 
  #   cross = None
  #   for i in range(len(sub)):
  #     if sub.loc[i, "p_cross"] <= 0.05: # If the crossing probability for that windspeed and fuel break is less than 5%
  #       if i > 0 and sub.loc[i-1, "p_cross"] > 0.05: # linear interpolation if the precedding current width was bigger than the threshold
  #         w1, p1 = sub.loc[i-1, "current_width"], sub.loc[i-1, "p_cross"]
  #         w2, p2 = sub.loc[i, "current_width"], sub.loc[i, "p_cross"]
  #         cross = round(float(w1 + (p1 - 0.05) / (p1 - p2) * (w2 - w1)), 4)
  #       else:
  #         cross = float(sub.loc[i, "current_width"])
  #       break
  #   cross_probs[float(ws)] = cross # The width threshold at that windspeed that led to fire not passing the fuel break for more than 5% (can be None)
  for ws, sub in summary2_df.groupby("wind_speed", sort = True):
    sub = sub.sort_values("current_width").reset_index(drop = True)
    cross_probs[float(ws)] = smallest_safe_width(sub, "p_cross")

  # Plotting P(break_crossed) vs current_width across wind speeds
  fig, ax = plt.subplots(figsize = (7.5, 4.8))
  for ws, sub in summary2_df.groupby("wind_speed", sort = True):
    ax.errorbar(
        sub["current_width"],
        sub["p_cross"],
        yerr = [sub["p_cross"] - sub["ci95_low"], sub["ci95_hi"] - sub["p_cross"]],
        marker = "o",
        capsize = 3,
        label = f"Windspeed = {ws}"
    ) 

  ax.axhline(0.05, color = "black", linestyle = "--", linewidth = 1, label = "5% Crossing Threshold")
  ax.set_xlabel("Fuel Break Width (cells)")
  ax.set_ylabel("Probability of crossing fuel break")
  ax.set_ylim(-0.03, 1.03)
  ax.set_title("RQ2: Break-Crossing Probability vs Break Width (Wilson 95% CI)")
  ax.legend(title = "Windspeed", frameon = False)
  ax.grid(alpha = 0.25)
  fig.tight_layout()
  fig.savefig(plot_path, dpi = 150)
  plt.close(fig)
  
  summary2_df.to_csv("rq2_summary.csv", index = False)
  return summary2_df, cross_probs


if __name__ == "__main__":
  # RQ1 Analysis
  raw_dict = rq1_sweep()
  raw_df = rq1_csv(raw_dict)
  df, thresh = analyze_rq1(raw_df)
  print(f"Fuel density threshold for each windspeed to reach the edge of the grid cell: {thresh}")

  print()
  print("# ================================================================== #")
  print()

  # RQ2 Analysis
  raw_dict2 = rq2_sweep()
  raw_df2 = rq2_csv(raw_dict2)
  df2, thresh2 = analyze_rq2(raw_df2)
  print(f"Fuel Break width threshold for each windspeed to reduce fire passing through: {thresh2}")