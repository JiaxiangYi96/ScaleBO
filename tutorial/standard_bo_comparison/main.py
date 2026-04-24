# run_bench.py
import os
import time
import pickle
import random
import pandas as pd
import torch
from time import sleep
from ScaleBO.opts.standard_bo import BayesOpt
from ScaleBO.problems.noiseless_functions import get_function, get_bounds


import f3dasm
from f3dasm import (DiscreteParameter, Domain, CategoricalParameter,
                    ExperimentData, ExperimentSample)
from f3dasm.datageneration import DataGenerator
DEVICE = torch.device("cpu")
DTYPE = torch.double


# -------------------- main runner --------------------
def run_single(function_name: str,
               dim: int,
               seed: int,
               model: str = 'GP',
               acq_type: str = 'log_ei',
               ) -> dict:
    # create folder
    OUT_DIR = f"results/{function_name}"
    os.makedirs(OUT_DIR, exist_ok=True)
    # get the number of initial points
    NUM_INIT = 2*dim
    N_ITERS = 200
    NOISE_LEVEL = 1e-4

    f = get_function(function_name)
    bounds = get_bounds(function_name, dim )

    bo = BayesOpt(bounds=bounds,
                  num_initial_points=NUM_INIT,
                  objective=f,
                  device=DEVICE,
                  seed=seed,
                  initial_sampling='sobol')

    t0 = time.time()
    best_x, best_y = bo.run(n_iterations=N_ITERS,
                            noise_level=NOISE_LEVEL,
                            acq_type=acq_type,
                            model=model,
                            )
    elapsed = time.time() - t0
    history_best_y = torch.stack(bo.history_best_y)  # (N_ITERS + 1, )
    history_best_x = torch.stack(bo.history_best_x)  # (N_ITERS + 1, d)
    all_X = bo.all_evaluated_X
    all_Y = bo.all_evaluated_Y

    # Build a dataframe of per-evaluation incumbent best
    results = {
        "function": function_name,
        "dim": dim,
        "trial": seed,
        "best_x": best_x.cpu().numpy(),
        "best_y": best_y.item(),
        "time_elapsed": elapsed,
        "history_best_y": history_best_y.cpu().numpy(),
        "history_best_x": history_best_x.cpu().numpy(),
        "all_X": all_X.cpu().numpy(),
        "all_Y": all_Y.cpu().numpy(),
    }
    return results


def create_experimentdata() -> None:
    """Create the experiment data for the UCI datasets for the proposed training
    """
    # FUNS: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    #     "sphere": sphere, "rastrigin": rastrigin, "rosenbrock": rosenbrock,
    #     "ackley": ackley, "griewank": griewank, "schwefel": schwefel,
    #     "levy": levy, "zakharov": zakharov, "styblinski_tang": styblinski_tang,
    # }

    seeds = [1, 2, 3, 4, 5]
    FUNCTIONS = ["ackley", "sphere", "rastrigin", "rosenbrock", "levy", "zakharov", "styblinski_tang", "griewank", "schwefel"]
    DIMS = [2, 10, 20, 50, 100]
    models = ["BNN", "GP"]
    # create design variables
    design_variables = []

    for fn in FUNCTIONS:
        for d in DIMS:
            for seed in seeds:
                for model in models:
                    design_variables.append([fn, d, seed, model])

    # save design variables tp pandas dataframe
    design_variables = pd.DataFrame(design_variables,
                                    columns=['function', 'dim', 'seed', 'model'])
    # create the experiment data via f3dasm
    domain = Domain()
    domain.add('function', CategoricalParameter(categories=['rosenbrock',
                                                            'ackley']))
    domain.add('seed', DiscreteParameter(
        lower_bound=1, upper_bound=10))
    domain.add('dim', DiscreteParameter(
        lower_bound=2, upper_bound=50, step=1))
    domain.add('model', CategoricalParameter(categories=['BNN', 'GP']))
    # create the experiment data
    data = ExperimentData(domain=domain)
    data.sample(sampler='random', n_samples=len(design_variables), seed=1)

    # replace the samples with the mesh_grid
    data.input_data.data['function'] = design_variables['function']
    data.input_data.data['dim'] = design_variables['dim']
    data.input_data.data['seed'] = design_variables['seed']
    data.input_data.data['model'] = design_variables['model']

    # add output data
    # add output data
    data.add_output_parameter('time_elapsed')
    data.add_output_parameter('best_y')
    # save the experiment data
    data.store(filename='exp_{}'.format('bo_comparison'))


class BoExperiments(DataGenerator):

    def execute(data: ExperimentSample) -> ExperimentSample:
        """execute the simulation for a single row of the DOE

        Parameters
        ----------
        data : ExperimentSample
            experiment sample from f3dasm

        Returns
        -------
        ExperimentSample
            experiment sample from f3dasm
        """

        # get one row of the DOE
        sample = data.experiment_sample
        # print job number to the screen
        print(f"job number {sample.job_number}")

        # get the design parameters of this row
        dim = sample.input_data['dim']
        seed = sample.input_data['seed']
        function_name = sample.input_data['function']
        model = sample.input_data['model']
        try:
            results = run_single(function_name=function_name,
                                    dim=dim,
                                    seed=seed,
                                    model=model,
            )
            # print running information
            print("=====================================")
            print("num_train: ", dim)
            print("function: ", function_name)
            print("model: ", model)
            print("seed: ", seed)
            print("best_y: ", results['best_y'])
            print("time_elapsed: ", results['time_elapsed'])
            print("=====================================")

            # save the results to pickle
            OUT_DIR = f"results/{function_name}"
            os.makedirs(OUT_DIR, exist_ok=True)
            with open(os.path.join(OUT_DIR, f"{function_name}_model_{model}_d_{dim}_trial_{seed}.pkl"), "wb") as f:
                pickle.dump(results, f)

            # update the output data
            sample.output_data['time_elapsed'] = results['time_elapsed']
            sample.output_data['best_y'] = results['best_y']

        except Exception as e:
            # print the error message
            print(e)

        return data

def execute_experimentdata() -> None:

    # load data from file
    data = f3dasm.ExperimentData.from_file(
        filename='exp_{}'.format('bo_comparison'))
    # run the function
    data.evaluate(BoExperiments(), mode='cluster')


if __name__ == '__main__':
    # run the function
    """ Main script distinguishes between the master and the workers."""

    if f3dasm.HPC_JOBID is None:
        """run the simulation locally"""
        create_experimentdata()
        execute_experimentdata()
    elif f3dasm.HPC_JOBID == 0:
        """run the simulation on cluster"""
        create_experimentdata()
        execute_experimentdata()
    elif f3dasm.HPC_JOBID > 0:
        """run the simulation on cluster"""
        try:
            sleep(20*f3dasm.HPC_JOBID)
            execute_experimentdata()
        except:
            sleep(30*f3dasm.HPC_JOBID)
            execute_experimentdata()
