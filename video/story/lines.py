"""Every narrated line of both films: (id, text). The takes, the edit and the subtitles all use these ids."""
AD = [
 ('a01', "Take water."),
 ('a02', "Trap it between two sheets of carbon, each one atom thin."),
 ('a03', "Now... squeeze."),
 ('a04', "No microscope can follow every atom."),
 ('a05', "A browser tab can."),
 ('a06', "Write it."),
 ('a07', "Run it."),
 ('a08', "Watch it move."),
 ('a09', "Every force, computed on your own machine. Your processor. Your graphics card."),
 ('a10', "Draw a simulation as a flowchart. Branch it. Check every line before it runs."),
 ('a11', "Crack a crystal. Melt gold. Walk around a protein."),
 ('a12', "And when you outgrow the tab, it writes the build for your own LAMMPS, and compares the two. Number by number."),
 ('a13', "So... what did the water do?"),
 ('a14', "It stood in line. Three layers, each one molecule deep."),
 ('a15', "LAMMPS Web GUI. Nothing to install. Nothing uploaded."),
 ('a16', "Open a tab. Squeeze something."),
]
TOUR = [
 # opening
 ('t01', "This is water, trapped between two sheets of graphene. By the end of this video, you will know how to build this simulation yourself, in a browser tab."),
 ('t02', "There is nothing to install, no account, and your files never leave your computer. Let's open it."),
 # first look
 ('t03', "This is LAMMPS Web GUI. LAMMPS is one of the most widely used molecular dynamics codes in the world, and this page is a workbench around it."),
 ('t04', "There are five modules along the top. You can build scripts, compile LAMMPS, look at structures, run simulations in a notebook, and test the results against your own LAMMPS."),
 ('t05', "And there are several themes, light and dark."),
 # viewer
 ('v01', "Let's warm up in the structure viewer. Its gallery has real simulations, molecules from biology, and materials."),
 ('v02', "This is a crack running through a crystal. Colour is speed, so you can see sound waves racing ahead of the tip."),
 ('v03', "Here is a piece of DNA. Drag to turn it, and scroll to come closer."),
 ('v04', "You can change how atoms are drawn: ball and stick, space filling, licorice, and more."),
 ('v05', "Click two atoms, and you get the distance between them. A third gives you the angle."),
 ('v06', "For a trajectory, the analysis tab draws the radial distribution function, the mean squared displacement, and the speeds of the atoms."),
 ('v07', "Your own files work the same way. Drop in a LAMMPS data file or dump, an XYZ, a PDB, or a CIF."),
 # builder
 ('b01', "Next, the script builder. If LAMMPS input is new to you, this is a good place to start."),
 ('b02', "Pick a template, and it opens as a flowchart. Every box is one command. Click a box, and its settings appear as a form."),
 ('b03', "On the left, you can search the whole command list, and add a step with one click."),
 ('b04', "Would you like to compare two versions of an idea? Fork the pipeline, and each branch becomes its own script."),
 ('b05', "The script check reads everything before you run it, and each finding points to the LAMMPS documentation it comes from."),
 ('b06', "When it looks right, copy it, download it, or send it straight to the notebook."),
 # notebook
 ('n01', "And this is the notebook, where the real work happens. Let's start with an empty one, and build our experiment."),
 ('n02', "First, the graphene. We choose real units, so lengths are in angstroms. The box repeats in x and y, but not in z."),
 ('n03', "This lattice is graphene: four carbon atoms in a small rectangular cell, one point four two angstroms apart. We repeat it sixteen by nine times."),
 ('n04', "Then we keep two slices of it, twenty two angstroms apart. A floor, and a lid."),
 ('n05', "Shift and Enter runs the cell. And there they are: two sheets of carbon."),
 ('n06', "Now the water. LAMMPS reads a molecule from a file, so we write that file right here, with a print command. One oxygen, two hydrogens, their charges, and the bonds between them."),
 ('n07', "We place four hundred and eighty of these molecules on a neat grid, each one turned at random."),
 ('n08', "The third cell is the physics. How strongly the oxygens attract each other. How water sticks to carbon. And because electric charges reach far, a long range solver, set up for a slab."),
 ('n09', "If you make a typing mistake, the run stops, tells you exactly what it did not recognise, and even suggests the right name. Fix it, and carry on."),
 ('n10', "We hold the carbon still, and minimize the energy, so that no two atoms start out too close."),
 ('n11', "Now the interesting part. We warm the water to three hundred kelvin, keep its molecules rigid, and turn the lid into a piston."),
 ('n12', "Every carbon atom in the lid gets the same small push. Together, that is one hundred megapascals. About a thousand times the pressure of the air around you."),
 ('n13', "We ask for the gap between the sheets in the output. And run."),
 ('n14', "The page found the graphics card in this computer, so the forces between atoms are computed there. Without one, it uses your processor cores."),
 ('n15', "Watch the grid. It melts almost at once, and the lid begins to fall. We have sped this part up."),
 ('n16', "The gap closes from twenty two angstroms to less than thirteen, and then bounces back a little. That is the water, pushing back."),
 ('n17', "Any column of the output can be plotted while it runs. Here is the gap, closing."),
 ('n18', "One last cell: the measurement. We cut the space between the sheets into thin slices, and average how much water is in each. We also save the oxygen atoms to a file."),
 ('n19', "When the run is done, that file loads back into the player with one click."),
 ('n20', "Now open the trajectory analysis, choose the z direction, and look at this. The water is not spread evenly. It stands in three layers."),
 ('n21', "This is the finer profile that our last cell wrote. Right against the carbon, the water is packed almost three times as densely as in a glass of water."),
 ('n22', "And that is real. Water squeezed this thin forms layers in experiments, too."),
 # take it with you
 ('m01', "From here, everything is yours to take. You can render the run as a video, with your own camera, colours and size."),
 ('m02', "You can open it in the structure viewer for a closer look."),
 ('m03', "You can download the log, the tables, and every file the run wrote. And save the notebook, or export it to share with others."),
 ('m04', "There are example notebooks to learn from, and because all of this is ordinary LAMMPS input, the same script runs on a cluster."),
 # compiler, tests, agents
 ('c01', "When you get that far, the compiler helper writes the build for you. Choose your system, the packages, and the hardware you want to run on."),
 ('c02', "Click a flag, and it tells you what it does. Then copy the finished script."),
 ('x01', "And how do you know the numbers are right? You can check. The native tests module runs the same inputs in this page and in your own LAMMPS, and puts the results side by side."),
 ('x02', "If you work with a coding agent, it can use the workbench as well. One command, and it can look up, check and run LAMMPS for you."),
 # close
 ('o01', "That's the tour. LAMMPS Web GUI is free for teaching and non-commercial research, and you can read its source on GitHub."),
 ('o02', "So open a tab, and squeeze something."),
]
SAY = {'LAMMPS': 'Lamps', 'GUI': 'G U I', 'SPC/E': 'S P C E', 'PDB': 'P D B', 'XYZ': 'X Y Z', 'CIF': 'C I F', 'DNA': 'D N A', 'x and y': 'X and Y', 'not in z': 'not in Z', 'the z direction': 'the Z direction'}
def spoken(t):
    for a, b in SAY.items(): t = t.replace(a, b)
    return t
if __name__ == '__main__':
    for n, L in (('AD', AD), ('TOUR', TOUR)): w = sum(len(t.split()) for _, t in L); print(n, len(L), 'lines', w, 'words', f'{w/150:.1f} min at 150 wpm')
