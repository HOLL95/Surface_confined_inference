import copy
import json
import os
from numbers import Number
from pathlib import Path

import numpy as np

import Surface_confined_inference as sci

from ._FileReader import _calculate_zero_point, _process_data, _sample_zero_params, _zero_option
from ._Grouping import initialise_grouping
from ._InitialiseExperiment import InitialiseMultiExperiment, validate_input_dict
from ._ParameterManager import ParameterManager
from ._Plotting import PlotManager
from ._utils import recursive_list_cast
from .SyntheticFuncs import create_times


class MultiExperiment(sci.BaseMultiExperiment, sci.OptionsAwareMixin):
    _manual_options=["class_keys", "classes", "input_params", "group_to_conditions", "group_to_class", "group_to_parameters"]
    _allowed_experiments=["FTACV","PSV","DCV","SWV","SquareWave","Trumpet"]
    #Options that change which parameters the optimiser sees, and so require them to be
    #re-validated and re-derived whenever the option is set, in whatever order that happens.
    #group_list is not a member because its own setter has to re-derive them before it can
    #build the plot manager
    _reinitialisation_options=["SWV_e0_shift", "SWV_gamma_decay", "seperated_parameters"]
    def __init__(self, input_params, **kwargs):
        self._internal_options = sci.MultiExperimentOptions(**kwargs)
        self._manager=None

        self.input_params=input_params

        self.file_list=self._internal_options.file_list

        self.class_keys=list(self.classes.keys())
        base_parameters=set()
        self._all_harmonics=set()
        for key in self.class_keys:
            base_parameters=base_parameters.union(self.classes[key]["class"].optim_list)
            if self.classes[key]["class"].experiment_type in ["FTACV","PSV"]:
                self._all_harmonics=self._all_harmonics.union(set(self.classes[key]["class"].Fourier_harmonics))
        self._all_harmonics=list(self._all_harmonics)
        #The union of the class optim_lists, which never changes. _all_parameters is what the
        #optimiser sees, and is re-derived from _base_parameters by _refresh_parameters
        self._base_parameters=list(base_parameters)
        self._all_parameters=list(self._base_parameters)
        self._validate_options()
    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name in self._reinitialisation_options:
            self._validate_options()
            self._refresh_parameters()
    def _validate_options(self):
        """
        Validation of the options in `_reinitialisation_options` against the experiment classes,
        run both on initialisation and whenever one of them is set afterwards.
        """
        if self._internal_options.SWV_e0_shift==True:
            for key in self.class_keys:
                if "SquareWave" in self.classes[key]["class"].experiment_type:
                    if "anodic" not in key and "cathodic" not in key:
                        raise ValueError(f"If SWV_e0_shift is set to True, then all SWV experiments must be identified as anodic or cathodic, not {key}")
    def _refresh_parameters(self):
        """
        Re-derive the simulation parameters from the current options. Only possible once the
        experiments have been grouped, as the groups are what parameters can be separated
        between - before then the options are simply stored, and applied by the `group_list`
        setter.
        """
        if self._manager is None:
            return
        self._manager.SWV_e0_shift=self._internal_options.SWV_e0_shift
        self._manager.SWV_gamma_decay=self._internal_options.SWV_gamma_decay
        self.group_to_parameters, self._all_parameters=self._manager.initialise_simulation_parameters(self._internal_options.seperated_parameters)
        if getattr(self, "_plot_manager", None) is not None:
            self._plot_manager.group_to_parameters=self.group_to_parameters
            self._plot_manager._all_parameters=self._all_parameters
    @property
    def input_params(self):
        return self._input_params
    @input_params.setter
    def input_params(self, parameters):
        for key in parameters.keys():
            if key not in self._allowed_experiments:
                raise ValueError(f"Experiment {key} not enabled for MultiExperiments (only {self._allowed_experiments})")
            validate_input_dict(parameters[key], [key])
        initialised_classes=InitialiseMultiExperiment(parameters, 
                                                    common=self._internal_options.common, 
                                                    boundaries=self._internal_options.boundaries,
                                                    normalise=self._internal_options.normalise,
                                                    sim_class=sci.SingleExperiment)
        self.classes=initialised_classes.classes
        self.class_keys=initialised_classes.all_keys
        self._input_params=parameters
    @property
    def file_list(self):
        return self._internal_options.file_list
    @file_list.setter
    def file_list(self, file_list):
        self._internal_options.file_list=file_list
        self.classes=_process_data(file_list, self.classes, self.class_keys)
        
    @property
    def group_list(self):
        if len(self._internal_options._group_list)==0:
            raise ValueError("Grouping of experiments into objectives hasn't been defined, please do so!")
        return self._internal_options._group_list
    @group_list.setter
    def group_list(self, group_list):
        self._internal_options._group_list=group_list
        self.group_to_conditions, self.group_to_class=initialise_grouping(group_list, self.classes)
        self._grouping_keys=list(self.group_to_conditions.keys())
        self._manager=ParameterManager(self._base_parameters, self.grouping_keys, self.classes, self._internal_options.SWV_e0_shift, self.group_to_class, SWV_gamma_decay=self._internal_options.SWV_gamma_decay)
        self._refresh_parameters()
        if self._internal_options.synthetic==True:
            self.classes=create_times(self.classes, self.class_keys)
        self._plot_manager=PlotManager(self)
    @property
    def grouping_keys(self):
        if len(self._internal_options._group_list)==0:
            raise ValueError("Grouping of experiments into objectives hasn't been defined, please do so!")
        return self._grouping_keys
    @property
    def seperated_parameters(self):
        return self._internal_options._seperated_parameters
    @seperated_parameters.setter
    def seperated_parameters(self, seperation_dict):
        #Storing only - the re-derivation is done by __setattr__, as `seperated_parameters` is
        #a member of _reinitialisation_options
        self._internal_options.seperated_parameters=seperation_dict

    def evaluate(self, parameters):
        simulation_params_dict=self._manager.parse_input(parameters)
        simulation_values_dict={}
        for classkey in self.class_keys:
            cls=self.classes[classkey]["class"]
            sim_params=simulation_params_dict[classkey]
            simulation_values_dict[classkey]=cls.simulate(sim_params, self.classes[classkey]["times"])
        return simulation_values_dict
    def optimise_simple_score(self, parameters):
        simulation_values=self.evaluate(parameters)
        return self.simple_score(simulation_values)
    def simple_score(self, simulation_values_dict):
        score_dict={}
        for groupkey in self.grouping_keys:
            current_score=0
            for classkey in self.group_to_class[groupkey]:
                cls=self.classes[classkey]["class"]
                if "type:ft" not in groupkey:
                    classscore=sci._utils.RMSE(simulation_values_dict[classkey], self.classes[classkey]["data"])
                else:
                    classscore=sci._utils.RMSE(cls.experiment_top_hat(self.classes[classkey]["times"],simulation_values_dict[classkey]), self.classes[classkey]["FT"])
                if "scaling" in self.group_to_conditions[groupkey]:
                    classscore=self.scale(classscore, groupkey, classkey)
                current_score+=classscore
            score_dict[groupkey]=current_score
        return score_dict
    @property
    def randomised_zero_point_keys(self):
        """
        Class keys whose zero point is drawn at random from within the boundaries, and
        so can be redrawn by `resample_zero_points`.
        """
        return [x for x in self.class_keys if _zero_option(self.classes[x])=="random"]
    def resample_zero_points(self, seed=None, class_keys=["all"]):
        """
        Redraw the zero point of every experiment configured with `Zero_params="random"`,
        taking a fresh independent sample from within the boundaries for each of them.

        Intended for cases where each independent optimisation run should be scored
        against its own reference point, rather than sharing the one generated when the
        data was first read.

        Args:
            seed: Seed for the generator used to draw the parameters, `None` for
                non-reproducible draws.
            class_keys list of strs: classes to resample, by default all of them.
                Classes not configured with `Zero_params="random"` are left alone.
        Returns:
            list of strs: the class keys that were resampled
        """
        rng=np.random.default_rng(seed)
        if class_keys[0]=="all":
            ckeys=self.class_keys
        else:
            ckeys=class_keys
        resampled=[]
        for ckey in ckeys:
            if ckey not in self.randomised_zero_point_keys:
                continue
            loc=self.classes[ckey]
            cls=loc["class"]
            zero_params=_sample_zero_params(ckey, cls, "random", rng=rng)
            self.classes[ckey]=_calculate_zero_point(ckey, cls, zero_params, loc)
            resampled.append(ckey)
        return resampled
    def results_table(self, parameters, mode="table", **kwargs):
        return self._manager.results_table(parameters, self.class_keys, mode=mode, **kwargs)
    def scale(self, value, groupkey, classkey):
        value=copy.deepcopy(value)
        cls=self.classes[classkey]["class"]
        if "divide" in self.group_to_conditions[groupkey]["scaling"]:
            for param in self.group_to_conditions[groupkey]["scaling"]["divide"]:
                value/=cls._internal_options.input_params[param]
        if "multiply" in self.group_to_conditions[groupkey]["scaling"]:
            for param in self.group_to_conditions[groupkey]["scaling"]["multiply"]:
                value*=cls._internal_options.input_params[param]  
        return value
    def save_class(self, dir_path="saved", **kwargs):
        if "include_data" not in kwargs:
            kwargs["include_data"]=True
        indv_class_path=os.path.join(dir_path, "individual_classes",)
        for element in ["classes", "data"]:
            Path(os.path.join(indv_class_path, element)).mkdir(parents=True, exist_ok=True)
        for classkey in self.class_keys:
            self.classes[classkey]["class"].save_class(os.path.join(indv_class_path, "classes",classkey))
            Path(os.path.join(indv_class_path, "data", classkey)).mkdir(parents=True, exist_ok=True)
            data_dict={}
            data_path=os.path.join(indv_class_path, "data", classkey)
            if kwargs["include_data"]==True:
                for attr in ["zero_point", "zero_sim", "FT", "zero_point_ft", "data", "times"]:
                    if attr in self.classes[classkey]:
                        with open(os.path.join(data_path, f"{attr}.txt"), "w") as f:
                            if isinstance(self.classes[classkey][attr], Number):
                                f.write(str(self.classes[classkey][attr]))
                            elif isinstance(self.classes[classkey][attr], np.ndarray):
                                if self.classes[classkey][attr].ndim==0:
                                    f.write(str(self.classes[classkey][attr]))
                                else:
                                    np.savetxt(f, self.classes[classkey][attr])
                            elif isinstance(self.classes[classkey][attr], str):
                                try:
                                    write_arg=float(self.classes[classkey][attr])
                                    f.write(str(write_arg))
                                except Exception:
                                    raise TypeError(f"Not castable to number when saving class:{classkey} element:{attr}, item:{self.classes[classkey][attr]}, type:{type(self.classes[classkey][attr])}")
                            else:
                                try:
                                    np.savetxt(f, self.classes[classkey][attr])
                                except Exception:
                                    raise TypeError(f"Not castable to number when saving class:{classkey} element:{attr}, item:{self.classes[classkey][attr]}, type:{type(self.classes[classkey][attr])}")
            if "Zero_params" in self.classes[classkey]:
                with open(os.path.join(data_path, "Zero_params.json"), "w") as f:
                    json.dump(self.classes[classkey]["Zero_params"], f, default=sci._utils.json_numpy_default)
            if len(data_dict)!=0:    
                data_path = os.path.join(indv_class_path,"data", f"{classkey}-data.json")
                with open(data_path, "w") as f:
                    json.dump(data_dict, f, default=sci._utils.json_numpy_default)
        multi_dict=self._internal_options.as_dict()
        multi_dict["include_data"]=kwargs["include_data"]
        multi_dict={key:recursive_list_cast(multi_dict[key]) for key in multi_dict.keys()}
        with open(os.path.join(dir_path, "multi_options.json"),"w") as f:
            json.dump(multi_dict, f, default=sci._utils.json_numpy_default)
    def check_grouping(self,):
        self._plot_manager.plot_results([], savename=None, show_legend=True, deced=False)
    def results(self, **kwargs):
        defaults={"show_legend":True,
                "savename":None,
                "target_key":[None],
                "sim_plot_options":"simple",
                "axes":None}
        for key in defaults.keys():
            if key not in kwargs:
                kwargs[key]=defaults[key]
        self._plot_manager.results(**kwargs)
    def plot_2d_pareto(self, **kwargs):
        self._plot_manager.plot_2d_pareto(**kwargs)
    def pareto_parameter_plot(self, **kwargs):
        self._plot_manager.pareto_parameter_plot(**kwargs)
    def change_class_options(self, option, value, class_keys=["all"]):
        """
        Convenience function to change options of all classes simultaneously
        Args:
            option str: Option name
            value: Option value
            class_keys list of strs: classes to apply the option to, by default will be all classes
        Returns:
            None
        """
        if class_keys[0]=="all":
            ckeys=self.class_keys
        else:
            ckeys=class_keys
        for ckey in ckeys:
            setattr(self.classes[ckey]["class"], option, value)
        

    
        


