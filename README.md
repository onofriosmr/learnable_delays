# Learnable Delays repository


To launch the Brusselator fixed and learnable delays ablation study.
Please run : 

To run for learnable delays : 
```bash 
sbatch learnable_delays/bash_scripts/launch_brusselator_ablation_exp.sh false learnt_delays
```

To run for fixed delays : 
```bash 
sbatch learnable_delays/bash_scripts/launch_brusselator_ablation_exp.sh true fixed_delays
```
