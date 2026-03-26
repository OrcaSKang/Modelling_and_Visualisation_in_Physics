# Cellular automata
**Conway's Game of Life and SIRS Model**

Python code to simulate the Conway's Game of Life in 2D

## Requirements
- numpy
- matplotlib
- import argparse

## Conway's Game of Life
In this simulation, 0 (white) is dead cell and 1 (black) is alive cell. 

### game_of_life.py
This code contains the function for the updating rule of game of life and generating visualisation of the simulation.

#### Arguments
- '-size', the size of the simulation box, Defualt=50
- '-type', the type of object in the simulation (or initialisation), it can be either between random, blinker and glider. Default='random'

#### Command line example
python game_of_life.py -size 50 -type glider

#### Output
Visualisation of the object or random initialisation condition in Conway's game of life simulation.

### equilibrium_gol.py
This code calculates the equilibration time and plot the distribution of the equilibration times for multiple simulations.

#### Arguments
- '-size', the size of the simulation box, Defualt=50
- '-sims', the number of simulations for the distribution, Default=500

#### Command line example
python equilibrium_gol.py -size 50 -sims 500

#### Output
A histogram of equilibration time.

### centre_of_mass.py
This code has a function that tracks the position of the centre of mass of a glider as a function of time. There are 2 ways of calculating the velocity of a glider, one is true net velocity and the other one is the average of instantaneous velocity. Hence, both mean velocities are plotted. As the glider may travel through the periodic boundry, it has been accounted when calculating the mean velocity.

#### Arguments
- '-size', the size of the simulation box, Defualt=20
- '-time_step', the number of time step to calculate the displacement and instantaneous velocity of the glider, Default=500

#### Command line example
python centre_of_mass.py -size 20 -time_step 30

#### Output
This code makes 2 plots for velocities as there are 2 ways to calculate it. One plot shows displacement vs time and the slope is the mean velocity and the other plot displays instantaneous velocity vs time and the average is the mean velocity.

## SIRS model for epidemics spreading
In this simulation, 0 (white) is susceptible state, 1 (red) is infected state and 2 (blue) is recovered state. 

### SIRS.py
This code contains the function for the updating rule of SIRS model and generating visualisation of the simulation for SIRS model.

#### Arguments
- '-size', the size of the simulation box, Defualt=50
- '-P_SI', the possibility from susceptible state to infected state, Default=0.5
- '-P_IR', the possibility from infected state to recovered state, Default=0.2
- '-P_RS', the possibility from recovered state to susceptible state, Default=0.05

#### Command line example
python SIRS.py -size 50 -P_SI 0.5 -P_IR 0.2 -P_RS 0.05

#### Output
Visualisation of SIRS model simulation with according posibilities.

### equilibrium_sirs.py
This code shows the visualisation of SIRS model with 3 different scenarios; One for obsorbing state (Susceptible states only), one for dynamical equilibrium and one for cyclic waves. It is initialised with susceptible states everywhere except indeteced sites at the centre of the grid.

#### Command line example
python equilibrium_sirs.py 

#### Output
3 visualisation for 3 different scenarios

### heatmap.py
This code generates a plot of heatmap. This heat map shows the value of the average fraction of infected sites for each value of P_SI , P_RS. The resolution of image is 0.05 for both P_SI and P_RS. Equilibration time of 100 sweep is applied and its runtime for each P_SI , P_RS values is 1000 sweeps.

#### Output
A heatmap of the average fraction of infected sites for each value of P_SI , P_RS.

### variance.py
It makes a plot of the variance of the number of infected sites with P_IR = P_RS = 0.5 and varying P_SI. An equilibrium time fo 100 sweeps is applied and 10000 sweeps are run for each data point. Each data point contains errorbar calculated by using jacknife method.

#### Output
A plot of the variance of the number of infected sites with P_IR = P_RS = 0.5 and varying P_SI with errorbars.

### immune.py
This simulates a case when there is a perminant vaccine to the infection (i.e. some places does not change from recovered state) and produces a plot of the average infected
fraction versus f_Im (immuned fraction) with probabilities of P_SI = P_IR = P_RS = 0.5

#### Output
A plot of the average infected fraction versus f_Im (immuned fraction).

**All plots will be saved as well as their data points in csv file format when the code is run.**