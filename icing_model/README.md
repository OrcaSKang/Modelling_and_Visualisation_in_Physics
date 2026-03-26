# Ising Model
**Monte Carlo (Metroplolis) Algorithm**

Python code for simulating the Ising model in 2D for Glauber or Kawasaki dynamics.

## ising_model.py
This code contains all function to run the simulation and amimation

### Requirements:

- None

### Command line example:

python ising_model.py -size 50 -temp 1 -type kawasaki -steps 10000000 -ani 1 -ms 0 -ec 0 -kec 0

### Arguments

- 'type', 'glauber' or 'kawasaki' dynamics. Default='glauber'
- 'size', The size of the system (area = size^2). Default=50
- 'temp', The temperature of the system (in units of coupling parameter, J=1). Default=1.0 
- 'steps', Number of interations to run in the animation. Default=99999999
- 'ani', Whether or not to show the animation (0/1). Default=0
- 'ms', Whether or not to plot magnetisation and susceptibility graph and save (0/1). Default=0
- 'ec', Whether or not to plot average energy and heat capacity and save(0/1). Default=0
- 'kec', Whether or not to plot average energy and heat capacity and save(0/1) for Kawasaki dynamics. Default=0

### Output

This depends on the values of ami, ms, ec and kec. If any of them == 1, it generates output accordingly.

If ms, ec, kec are all 1, data will be saved as .dat file.

This code simulates ising model for Glauber and Kawasaki dynamics and movie of it.
It also can produce plots such as magnetisation of the system and susceptibility as well as average energy and heat capacity for different temperature values. For average density and heat capacity, Kawasaki dynamics can be applied.