Description
--

This depository contains the code for the article [Reconstructing monosynaptic connectivity in a partially observed network using Hawkes processes](link). 

Usage
--
The file 'expe_and_results_Fig2.ipynb' contains the code to reproduce Figure 2.

The file 'expe_Fig4_6.ipynb' contains the code to reproduce the numerical results of Figures 4 and 6 and the file 'results_Fig4_6.ipynb' contains the code to plot the figures. 

The file 'expe_tab1.ipynb' contains the code to reproduce the numerical results of Table 1 and the file 'results_tab1.ipynb' contains the code to show the results. 

The file 'expe_Fig10.ipynb' contains the code to reproduce the numerical results of Figure 10 and the file 'results_Fig10.ipynb' contains the code to show the results. 

The file 'clean_functions.py' contains the functions needed in the files mentionned above ; in particular, it contains the implementation of Algorithm 1 (see function 'Descent').

The folder 'code_and_data_NS' contains the code and data needed to get the reconstructed graphs of neurospheres data with the method of Rebecchi et al. (2026) that we use in Tables 1,2 and 3, as well as data visualization. The code should be run before 'expe_tab1.ipynb', 'results_tab1.ipynb', 'expe_Fig10.ipynb' and 'results_Fig10.ipynb'.

The code to run the method of Rebecchi et al. (2026) requires the installation of the nm-bridge library (see 'Installation' section of https://neuromod.gitlabpages.inria.fr/software/nm-bridge)

The data was recorded by the company [FinalSpark](https://finalspark.com).



