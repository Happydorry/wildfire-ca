To run the simulation, and get the within replication (saved as rq1_results.csv and rq2_results.csv) and across replication data (saved as rq1_summary.csv and rq2_summary.csv).
Please follow these steps:
1. Clone the repository into your local folder
2. Within the project folder, run this command to get the libraries: py -m pip install numpy pandas matplotlib scipy rasterio
3. Once the libraries are installed, run: py experiments.py
4. Alternatively, using the existing virtual environment: .\.wildfirevenv\Scripts\python.exe experiments.py
   
After running experiments.py, the generated files will be:
rq1_results.csv (within replication data)
rq2_results.csv (within replication data)
rq1_summary.csv (across replication data)
rq2_summary.csv (across replication data)
fig1_rq1_edge_prob.png (plotted graph to show the relationship between fuel density and wind speed in reaching the edges of the grid cell for more than 50% of a particular seed run)
fig2_rq2_fire_cross.png (plotted graph showing the relationship between wind speed, fuel break widths, and how the fuel break can stop the fire spread)
