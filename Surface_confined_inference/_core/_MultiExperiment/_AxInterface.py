import copy
import logging
import os
import sys
import subprocess
import time
from pathlib import Path

import numpy as np
import submitit

from Surface_confined_inference._utils._optional import AX_HINT, MissingDependency

try:
    import torch
    from ax.service.ax_client import AxClient
    from ax.service.utils.instantiation import ObjectiveProperties
except ImportError:
    torch = MissingDependency("torch", AX_HINT)
    AxClient = MissingDependency("ax-platform", AX_HINT)
    ObjectiveProperties = MissingDependency("ax-platform", AX_HINT)
from scipy.signal import decimate

import Surface_confined_inference as sci

from .AxParetoFuncs import pool_pareto
from ._FileReader import _calculate_zero_point
from ._Grouping import check_ax_grouping_keys


class AxInterface(sci.OptionsAwareMixin):
    def __init__(self,**kwargs):
        if not AxClient:
            AxClient()  # raises ImportError with install hint
        self._internal_options = sci.AxInterfaceOptions(**kwargs)
        dirs=["clients","evaluator","pareto_points"]
        for dir in dirs:
            Path(os.path.join(self._internal_options.results_directory, dir)).mkdir(exist_ok=True)
        if self._internal_options.GPU !="none":
            optimal_threads = min(8, self._internal_options.num_cpu)
            torch.set_num_threads(optimal_threads)
            os.environ['OMP_NUM_THREADS'] = str(optimal_threads)
            os.environ['MKL_NUM_THREADS'] = str(optimal_threads)
            os.environ['OPENBLAS_NUM_THREADS'] = str(optimal_threads)
            
        environs=["IN_ARC", "IN_VIKING"]
        self._environ="Local"
        for environ in environs:
            if  os.environ.get(environ, '').lower() in ('true', '1', 'yes'):
                self._environ=environ
        if self._environ is not None:
            if self._environ=="IN_VIKING" or self._environ=="IN_ARC" or self._environ=="Local":
                self._environ_args={
                    "cpus_per_task": "cpus_per_task",
                    "slurm_partition": "slurm_partition", 
                    "slurm_job_name": "slurm_job_name",
                    "slurm_account": "slurm_account",
                    "mem_gb": "mem_gb",
                    "timeout_min": "timeout_min",
                    "slurm_mail_user": "slurm_mail_user",
                    "slurm_mail_type": "slurm_mail_type",
                    "slurm_qos":"slurm_qos"
                }
            if self._environ=="IN_ARC":
             self._environ_args["mem_gb"]="slurm_mem_per_cpu"
    def __getstate__(self):
        #submitit cloudpickles self for every submitted bound method (once per array task).
        #The MultiExperiment holds all experimental data (~60MB), and every remote method
        #reloads it from results_directory/evaluator, so leave it out of the pickle
        state=self.__dict__.copy()
        state.pop("_cls", None)
        return state
    def set_memory(self, memory):
        if self._environ=="IN_VIKING":
            return memory
        elif self._environ=="IN_ARC":
            return int((memory * 1024) // self._internal_options.num_cpu)
    def run(self,job_number):
        cls=sci.BaseMultiExperiment.from_directory(os.path.join(self._internal_options.results_directory,"evaluator"))
        #The zero point (and so the client's thresholds) is calculated here rather than in
        #setup_client, so the simulations run as part of the job and not at submission
        self.apply_zero_parameters(cls)
        if self._internal_options.independent_zero_points==True:
            #Each run gets its own reference point, and therefore its own thresholds
            resampled=cls.resample_zero_points(seed=job_number)
            print(f"Run {job_number} resampled the zero point of: {', '.join(resampled)}")
        self.ax_client=self.build_ax_client(cls, self.get_zero_point_scores(cls))
        for i in range(0, self._internal_options.num_iterations):
            parameters, trial_index = self.ax_client.get_next_trial()
            self.ax_client.complete_trial(trial_index=trial_index, raw_data=cls.optimise_simple_score(parameters))
            self.ax_client.save_to_json_file(filepath=os.path.join(self._internal_options.results_directory, "clients", f"ax_client_run_{job_number}.json"))
    def init_sim_executor(self, name, timeout=None, dependency=None):
        if self._internal_options.in_cluster==True:

            executor=submitit.AutoExecutor(folder=self._internal_options.log_directory)
        else:
            executor=submitit.LocalExecutor(folder=self._internal_options.log_directory)

        if timeout is None:
            timeout=self._internal_options.max_run_time*60
        arg_dict = {
            self._environ_args["timeout_min"]: timeout,
            self._environ_args["cpus_per_task"]: self._internal_options.num_cpu,
            self._environ_args["slurm_partition"]: "nodes",
            self._environ_args["slurm_job_name"]: self._internal_options.name+"_"+name,
            self._environ_args["slurm_account"]: self._internal_options.project,
            self._environ_args["mem_gb"]: self.set_memory(self._internal_options.GB_ram)
        }
        if self._internal_options.QOS !="none":
            arg_dict[self._environ_args["slurm_qos"]]=self._internal_options.QOS
        if self._environ=="IN_ARC":
            if arg_dict[self._environ_args["timeout_min"]]<12*60:
                arg_dict[self._environ_args["slurm_partition"]]="short"
            if arg_dict[self._environ_args["timeout_min"]]<48*60:
                arg_dict[self._environ_args["slurm_partition"]]="medium"
            else:
                arg_dict[self._environ_args["slurm_partition"]]="long"

        if self._internal_options.email != "":
            arg_dict.update({
                self._environ_args["slurm_mail_user"]: self._internal_options.email,
                self._environ_args["slurm_mail_type"]: "END, FAIL"
            })
        
        executor.update_parameters(**arg_dict)
        return executor

    def init_process_executor(self, name, **kwargs):
        if "timeout" not in kwargs:
            kwargs["timeout"]=20
        if "dependency" not in kwargs:
            kwargs["dependency"]=None
        if "criteria" not in kwargs:
            kwargs["criteria"]="afterok"
        if "cpu_count" not in kwargs:
            kwargs["cpu_count"]=1
        timeout=kwargs["timeout"]
        dependency=kwargs["dependency"]
        criteria=kwargs["criteria"]
        if self._internal_options.in_cluster==True:
            executor=submitit.AutoExecutor(folder=self._internal_options.log_directory)
        else:
            executor=submitit.LocalExecutor(folder=self._internal_options.log_directory)
        arg_dict = {
            self._environ_args["cpus_per_task"]: kwargs["cpu_count"],
            self._environ_args["slurm_partition"]: "nodes",
            self._environ_args["slurm_job_name"]: self._internal_options.name + "_" + name,
            self._environ_args["slurm_account"]: self._internal_options.project,
            self._environ_args["mem_gb"]: self.set_memory(self._internal_options.GB_ram),
            self._environ_args["timeout_min"]: timeout,
        }
        if self._environ=="IN_ARC":
            arg_dict[self._environ_args["slurm_partition"]]= "short"
        if self._internal_options.email != "":
            arg_dict.update({
                self._environ_args["slurm_mail_user"]: self._internal_options.email,
                self._environ_args["slurm_mail_type"]: "END, FAIL"
            })
        executor.update_parameters(**arg_dict)
        if dependency is not None:
            executor.update_parameters(slurm_additional_parameters={
                            "dependency": f"{criteria}:{':'.join(dependency)}"
                            })
        return executor
    def experiment(self,):
        if os.path.isdir(self._internal_options.results_directory) is True:
            for directory in ["clients", "pareto_points"]:
                path=os.path.join(self._internal_options.results_directory, directory)
                if len(os.listdir(path))>0:
                    raise ValueError(f"Results directory '{path}' must be empty (contains ({os.listdir(path)}))")
        with open(os.path.join(self._internal_options.results_directory, "decimation.txt"), "w") as f:
            f.write(str(self._internal_options.front_decimation))
        exp_job_ids=self.run_inference()
        pool_job=self.pool_inference_results(dependency=exp_job_ids, criteria="afterany")
        if self._internal_options.simulate_front==True:
            submitted_sim_job=self.simulate_fronts(dependency=pool_job)
        if self._internal_options.rclone_directory!="":
            if self._internal_options.simulate_front is True:
                depend = submitted_sim_job
            else:
                depend = pool_job
            self.rclone_results(dependency=depend)
    def restart(self, start_point):
        valid_start_points=["pool", "simulate", "rclone"]
        if start_point not in valid_start_points:
            raise ValueError(f"{start_point} not in allowed restart point ({valid_start_points})")
        dependency=None
        logging.basicConfig(filename='restart.log', level=logging.INFO, 
                    format='%(asctime)s - %(levelname)s - %(message)s')
        try:
         logging.info("Starting the experiment.")
         if start_point == "pool":
            dependency = self.pool_inference_results(dependency=dependency)
         if start_point in ["pool", "simulate"] and self._internal_options.simulate_front is True:
            dependency = self.simulate_fronts(dependency=dependency)
         if self._internal_options.rclone_directory != "":
            self.rclone_results(dependency=dependency)
         logging.info("Experiment finished successfully.")

        except Exception as e:
         logging.error("An unhandled exception occurred!", exc_info=True)
         print(f"FATAL ERROR: {e}. Check job_debug.log for details.", file=sys.stderr)
         sys.exit(1) 


    def run_inference(self, ):
        exp_executor=self.init_sim_executor("experiment")
        if self._internal_options.GPU !="none":
            exp_executor.update_parameters(slurm_gres=self._internal_options.GPU)
        run_experiment=exp_executor.map_array(self.run, range(0, self._internal_options.independent_runs))
        exp_job_ids = [job.job_id for job in run_experiment]
        return exp_job_ids
    def pool_inference_results(self,dependency=None, criteria="afterok"):
        pool_handler=self.init_process_executor("pool", timeout=30, dependency=dependency, criteria=criteria)
        job=pool_handler.submit(pool_pareto, 
                                os.path.join(self._internal_options.results_directory, "clients"), 
                                self._cls.grouping_keys, 
                                self._cls._all_parameters,
                                os.path.join(self._internal_options.results_directory, "pareto_points"))
        return [job.job_id]
    def simulate_fronts(self, dependency=None):
        spawn_handler=self.init_process_executor("spawn_simulations", timeout=10, dependency=dependency, cpu_count=self._internal_options.num_cpu)
        submitted_sim_job=spawn_handler.submit(self.spawn_bulk_simulation)
        return [submitted_sim_job.job_id]
    def rclone_results(self, dependency=None):
        spawn_handler=self.init_process_executor("spawn_rclone", timeout=2, dependency=dependency)
        spawn_handler.submit(self.spawn_rclone, self._internal_options.simulate_front, dependency)   
        return None
            
    def setup_client(self, MultiExperimentInstance):
        if isinstance(MultiExperimentInstance, str):
            try:
                self._cls=sci.BaseMultiExperiment.from_directory(MultiExperimentInstance)
            except Exception as e:
                raise ValueError(f"Failed to load MultiExperiment class: {e!s}")
        elif MultiExperimentInstance.__class__.__name__ !="MultiExperiment":
            raise ValueError(f"Instance needs to be Surface_confined_inference.MultiExperiment, not {MultiExperimentInstance.__class__.__name__}")
        else:
            self._cls=MultiExperimentInstance
        #Checked here so that unusable group keys fail before any jobs are submitted
        check_ax_grouping_keys(self._cls.grouping_keys)
        max_cpu=self._internal_options.num_cpu
        for classkey in self._cls.class_keys:
            cls=self._cls.classes[classkey]["class"]
            if hasattr(cls._internal_options, "num_cpu"):
                max_cpu=max(max_cpu, cls._internal_options.num_cpu)
        self._internal_options.num_cpu=max_cpu
        if self._internal_options.independent_zero_points==True and len(self._cls.randomised_zero_point_keys)==0:
            raise ValueError("independent_zero_points requires at least one experiment with `Zero_params` set to \"random\", so that there is something to resample")
        #Only checked here - the zero point itself is calculated in each run
        self.check_zero_parameters(self._cls)
        self._cls.save_class(dir_path=os.path.join(self._internal_options.results_directory,"evaluator"), include_data=True)
        if self._internal_options.simulate_front==True:
            for classkey in self._cls.class_keys:
                Path(os.path.join(self._internal_options.results_directory, "simulations", classkey)).mkdir(exist_ok=True,parents=True)
    def build_ax_client(self, cls, thresholds):
        check_ax_grouping_keys(cls.grouping_keys)
        if self._internal_options.GPU !="none":
            ax_client=AxClient(torch_device=torch.device("cuda"))
        else:
            ax_client=AxClient()
        param_arg=[
                    {
                        "name": x,
                        "type": "range",
                        "value_type":"float",
                        "bounds": [0.0, 1.0],
                    }
                    if "offset" not in x else

                    {
                        "name": x,
                        "type": "range",
                        "value_type":"float",
                        "bounds": [0.0, 0.2],
                    }

                    for x in cls._all_parameters
                ]

        objectives={key:ObjectiveProperties(minimize=True, threshold=thresholds[key]) for key in cls.grouping_keys}
        input_dict=dict(
            name=self._internal_options.name,
            parameters=param_arg,
            objectives=objectives,
            overwrite_existing_experiment=False,
            is_test=False,
        )
        if len(self._internal_options.input_constraints)>0:
            input_dict["parameter_constraints"]=self._internal_options.input_constraints
        ax_client.create_experiment(**input_dict)
        return ax_client
    def apply_zero_parameters(self, cls):
        """
        Recalculate the zero point of every experiment (SWV included) by simulating the
        parameter values given in the `zero_parameters` option, so that the initial
        hypervolume reference point comes from a single, manually specified parameter set.
        Does nothing if `zero_parameters` is empty. Each experiment's `Zero_params` is left
        alone, so experiments marked "random" can still be resampled per run.
        """
        zero_parameters=self._internal_options.zero_parameters
        if len(zero_parameters)==0:
            return
        self.check_zero_parameters(cls)
        #SWV E0 offsets default to no shift, and SWV gamma decay to no decay
        values={x:zero_parameters.get(x, 0) for x in cls._all_parameters}
        class_params=cls._manager.parse_input(values)
        for classkey in cls.class_keys:
            loc=cls.classes[classkey]
            cls.classes[classkey]=_calculate_zero_point(classkey, loc["class"], class_params[classkey], loc)
    def check_zero_parameters(self, cls):
        """
        Check the `zero_parameters` option provides a value for every parameter being optimised
        (other than SWV E0 offsets and gamma decays), and nothing else.
        """
        zero_parameters=self._internal_options.zero_parameters
        if len(zero_parameters)==0:
            return
        #Keyed by the optimiser's parameter names, so separated parameters (e.g. E0_std_1, E0_std_2)
        #are given individually, and mapped onto each class the same way as in `evaluate`
        missing=[x for x in cls._all_parameters if "_offset" not in x and not x.endswith("_decay") and x not in zero_parameters]
        if len(missing)>0:
            raise ValueError(f"zero_parameters is missing values for: {', '.join(missing)}")
        unknown=[x for x in zero_parameters if x not in cls._all_parameters]
        if len(unknown)>0:
            raise ValueError(f"zero_parameters contains parameters not being optimised: {', '.join(unknown)} (expected {', '.join(cls._all_parameters)})")
    def get_zero_point_scores(self, cls=None):
        if cls is None:
            cls=self._cls
        zero_dict={}
        for classkey in cls.class_keys:
            zero_dict[classkey]=cls.classes[classkey]["zero_sim"]
        return cls.simple_score(zero_dict)
    def spawn_bulk_simulation(self, ):
        cls=sci.BaseMultiExperiment.from_directory(os.path.join(self._internal_options.results_directory,"evaluator"))
        with open(os.path.join(self._internal_options.results_directory, "pareto_points", "num_points.txt")) as f:
            num_points=int(f.readline())
        node_chunks=min(num_points, self._internal_options.max_simulation_tasks)
        process_per_chunk=int(np.ceil(num_points/node_chunks))
        quit_point=int(np.ceil(num_points/process_per_chunk))
        start=time.time()
        cls.evaluate(np.random.rand(len(cls._all_parameters)))
        dummy_time=time.time()-start
        total_time=int((int(dummy_time/60)+5)*process_per_chunk)
        simulation_executor=self.init_sim_executor("simulation", timeout=total_time)
        #Module-level function rather than a bound method, so each task's pickle only holds these arguments
        jobs = simulation_executor.map_array(run_bulk_simulation,
                                            [self._internal_options.results_directory]*quit_point,
                                            [self._internal_options.front_decimation]*quit_point,
                                            range(0, quit_point),
                                            [process_per_chunk]*quit_point)
        job_ids = [job.job_id for job in jobs]

   
        id_path = os.path.join(self._internal_options.results_directory, "pareto_points", "jobids_bulk_sim.txt")
        with open(id_path, "w") as f:
            f.write(":".join(job_ids))

    def spawn_rclone(self, simulated_front, dependency=None):
        if simulated_front==True:
            jobid_path = os.path.join(self._internal_options.results_directory, "pareto_points", "jobids_bulk_sim.txt")
            with open(jobid_path) as f:
                sim_job_ids = f.read().strip()
            dependency=[sim_job_ids]
        elif dependency is not None:
            pass
        else:
            raise ValueError("Either simulated front needs to be True, or dependency needs to not be None")
        rclone_executor=self.init_process_executor("rclone", timeout=60, dependency=dependency)
        rclone_executor.submit(self.rclone)
    def rclone(self):
       
        command=["rclone", "copy", self._internal_options.results_directory, self._internal_options.rclone_directory]
        subprocess.run("module load rclone && "+ " ".join(command), shell=True, executable="/bin/bash")


def run_bulk_simulation(results_directory, dec_factor, index, chunk_size):
    print("spawn3")
    cls=sci.BaseMultiExperiment.from_directory(os.path.join(results_directory,"evaluator"))
    with open(os.path.join(results_directory, "pareto_points", "parameters.txt")) as f:
        param_values = np.loadtxt(f, skiprows=1)
        f.seek(0)
        params = f.readline().strip().split()[1:]

    save_dict={}
    for classkey in cls.class_keys:
        if cls.classes[classkey]["class"].experiment_type in ["FTACV","PSV"]:
            dec_time=decimate(copy.deepcopy(cls.classes[classkey]["times"]), dec_factor)
            size=chunk_size+1
            save_dict[classkey]=np.zeros((len(dec_time), size))
            save_dict[classkey][:,0]=dec_time
        else:
            save_dict[classkey]=None

    counter=1

    for i in range(index*chunk_size, ((index+1)*chunk_size)):
        if param_values.shape[0]-1<i:
         break
        parameters=dict(zip(params, param_values[i,:]))
        param_value_list=[parameters[x] for x in cls._all_parameters]
        simulation_dict=cls.evaluate(param_value_list)
        for classkey in cls.class_keys:
            if cls.classes[classkey]["class"].experiment_type in ["FTACV","PSV"]:
                dec_current=decimate(simulation_dict[classkey], dec_factor)
            else:
                dec_current=simulation_dict[classkey]
            if save_dict[classkey] is not None:
             save_dict[classkey][:,counter]=dec_current
            else:
             save_dict[classkey]=np.zeros((len(dec_current), chunk_size+1))
             save_dict[classkey][:,0]=list(range(0, len(dec_current)))
             save_dict[classkey][:,counter]=dec_current
        counter+=1
    for classkey in cls.class_keys:
        filepath=os.path.join(results_directory, "simulations", classkey, "simulations_%d_%d.txt" % (index*chunk_size, ((index+1)*chunk_size)))
        with open(filepath, "w") as f:
            np.savetxt(f, save_dict[classkey])
        

        
