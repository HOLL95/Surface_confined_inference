
import os
import re

import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt
import Surface_confined_inference as sci


def _match_files(key_parts, addresses):
    """
    Files whose name contains every part of an experiment key as a whole token, i.e. not preceded
    by a letter, digit or "." and not followed by a letter or digit. Plain substring matching would
    let e.g. "5.0_Hz" match "25.0_Hz", and "set1" match "set10".
    """
    patterns=[re.compile(r"(?<![0-9A-Za-z.])"+re.escape(part)+r"(?![0-9A-Za-z])") for part in key_parts]
    return [x for x in addresses if all(p.search(os.path.basename(x)) for p in patterns)]
def _process_data(addresses, class_list, class_keys):
    if len(addresses)==0:
        return class_list
    for experiment_key in class_keys:
        loc=class_list[experiment_key]
        cls=loc["class"]
        key_parts = experiment_key.split("-")
        matching_files = _match_files(key_parts, addresses)

        if not matching_files:
            raise FileNotFoundError(f"No matching file containing {key_parts} found in provided file_list")
        if len(matching_files)>1:
            raise ValueError(f"More than one file matches {key_parts}: {[os.path.basename(x) for x in matching_files]}")

        file = matching_files[0]
        
        print(f"Reading file for: {experiment_key}")
        try:
            try:
                data = np.loadtxt(file, delimiter=",")
            except:
                data = np.loadtxt(file)
        except:
            raise
        process_dict={"FTACV":_process_ts_data,"DCV":_process_ts_data,"PSV":_process_ts_data, "SWV":_process_swv_data, "SquareWave":_process_swv_data}     
        if cls.experiment_type not in process_dict:
            raise KeyError(f"Experiment {experiment_key} needs to contain one of {process_dict.keys()}")
        else:
            class_list[experiment_key]=process_dict[cls.experiment_type](experiment_key, data,loc)
    return class_list
def _zero_option(loc):
    """
    The zero point option of an experiment: `Zero_params` itself for time series
    experiments, or the optional "zero_point" entry of the baseline dict for SWV
    (whose `Zero_params` otherwise only configures baseline subtraction).
    """
    zero_params=loc.get("Zero_params")
    if isinstance(zero_params, dict):
        return zero_params.get("zero_point")
    return zero_params
def _sample_zero_params(experiment_key, cls, zero_option, rng=None):
        """
        Resolve a `Zero_params` option into the parameter values used for the zero point.

        Parameters:
        -----------
        experiment_key : str
            Unique experiment identifier.
        cls : sci.SingleExperiment
            Simulation class the zero point belongs to.
        zero_option : None, list or str
            Either an explicit list of parameters, "midpoint", "random" or None.
        rng : numpy.random.Generator, optional
            Generator used for the "random" option. A fresh default generator is
            created if none is provided, so repeated calls give independent draws.

        Returns:
        --------
        None if no zero point is requested, otherwise a list of parameter values.
        """
        if zero_option is None:
            return None
        elif isinstance(zero_option, list):
            return zero_option
        elif hasattr(cls, "boundaries") is False:
            raise ValueError(f"Class doesn't contain boundaries for normalisation required for method {zero_option}")
        elif zero_option=="midpoint":
            return cls.change_normalisation_group([0.5 for x in cls.optim_list], "un_norm")
        elif zero_option=="random":
            if rng is None:
                rng=np.random.default_rng()
            return cls.change_normalisation_group(rng.random(len(cls.optim_list)), "un_norm")
        else:
            raise ValueError(f"Zero params for {experiment_key} must be one of midpoint, random, a list of parameters or None, not {zero_option}")
def _calculate_zero_point(experiment_key, cls, zero_params, loc):
        """
        Simulate the zero point and store the resulting scores against the data.

        Requires `loc["data"]` and `loc["times"]` to have been populated already.

        Parameters:
        -----------
        experiment_key : str
            Unique experiment identifier.
        cls : sci.SingleExperiment
            Simulation class the zero point belongs to.
        zero_params : list
            Parameter values for the zero point simulation.
        loc : dict
            Class dictionary, modified in place.
        """
        norm_time=loc["times"]
        norm_current=loc["data"]
        # Generate zero point for error calculation
        dummy_zero_class = sci.SingleExperiment(
            cls.experiment_type,
            cls._internal_options.input_params,
            problem="forwards",
            normalise_parameters=False,
            model=cls.model,
            #Carried over as well, otherwise a mechanism experiment silently gets
            #a built-in model for its zero point.
            mechanism=cls._internal_options.mechanism
        )
        dummy_zero_class.fixed_parameters=cls.fixed_parameters
        dummy_zero_class.dispersion_bins = [1]
        dummy_zero_class.optim_list = cls.optim_list


        worst_case = dummy_zero_class.simulate(
            zero_params,
            norm_time
        )


        loc["zero_point"] = sci._utils.RMSE(worst_case, norm_current)
        loc["zero_sim"]=worst_case
        #No Fourier transform for DCV, and a top hat is meaningless for square wave data
        if cls.experiment_type not in ["DCV", "SquareWave", "SWV"]:
            #The log floor comes from the data, so that the data, zero point and every later
            #simulation are compared using the same floor. Set once, and saved with the class
            if cls.Fourier_function=="log" and cls.Fourier_log_floor is None:
                cls.Fourier_log_floor=sci.estimate_Fourier_noise_floor(norm_time, norm_current,
                                                                        Fourier_window=cls.Fourier_window,
                                                                        top_hat_width=cls.top_hat_width,
                                                                        Fourier_harmonics=cls.Fourier_harmonics)
            loc["FT"] = cls.experiment_top_hat(norm_time, norm_current)#
            ft_worst_case = cls.experiment_top_hat(norm_time, worst_case)
            loc["zero_point_ft"] = sci._utils.RMSE(ft_worst_case, loc["FT"])
        return loc
def _process_ts_data(experiment_key, data,  loc):
        """
        Process FTACV data.

        Parameters:
        -----------
        experiment_key : str
            Unique experiment identifier.
        data : numpy.ndarray
            Experimental data array.
        """
        cls=loc["class"]
        zero_option=loc["Zero_params"]
        time=data[:,0]
        current=data[:,1]
        norm_current = cls.nondim_i(current)
        norm_time = cls.nondim_t(time)

        # Store in class dictionary
        loc["data"] = norm_current
        loc["times"] = norm_time
        zero_params=_sample_zero_params(experiment_key, cls, zero_option)
        if zero_params is None:
            return loc
        return _calculate_zero_point(experiment_key, cls, zero_params, loc)
def _process_swv_data(experiment_key, data, loc):
        """
        Process SWV data.
        
        Parameters:
        -----------
        experiment_key : str
            Unique experiment identifier.
        data : numpy.ndarray
            Experimental data array.
        """
        current = data[:-1, 1]
        cls = loc["class"]
        zero_params=loc["Zero_params"]
        if zero_params is not None and not isinstance(zero_params, dict):
            raise ValueError(f"Zero_params for SWV experiment {experiment_key} must be a dict (or None) with the keys potential_window, thinning and smoothing, and optionally zero_point")
        # Configure class
        
        
        
        
        # Calculate times and voltages
        times = cls.calculate_times()
        voltage = cls.get_voltage(times)
        pot = np.array([voltage[int(x)] for x in cls._ExperimentHandler.SW_params["b_idx"]])
        
        # Apply baseline correction
        if zero_params is not None:
            signal_region = zero_params["potential_window"]
            noise_spacing = zero_params["thinning"]
            roll = zero_params["smoothing"]
            before = np.where(pot < signal_region[0])
            after = np.where(pot > signal_region[1])
            midpoints=np.arange(before[0][-1]+1, after[0][0]-1, noise_spacing)
            noise_data = []
            noise_indices=np.append(before, after)
            
            midded_current = sci._utils.moving_avg(current, roll)
            noise_current=np.append(midded_current[before], midded_current[after])
            for sequence in [pot, midded_current]:
                catted_sequence = np.concatenate([
                    sequence[before][roll+noise_spacing::noise_spacing],
                    sequence[after][roll+noise_spacing::noise_spacing]
                ])
                noise_data.append(catted_sequence)
            
            noise_data[1]=np.append(noise_data[1], np.interp(midpoints, noise_indices, noise_current))
            noise_data[0]=np.append(noise_data[0], [pot[x] for x in midpoints])
            sort_args = np.argsort(noise_data[0])
            sorted_x = [noise_data[0][x] for x in sort_args]
            sorted_y = [noise_data[1][x] for x in sort_args]
            
            # Apply cubic spline for baseline correction
            CS = CubicSpline(sorted_x, sorted_y)
            
            # Store normalized data
            loc["data"] = cls.nondim_i(current - CS(pot))
            """fig,ax=plt.subplots(1,2)
            ax[0].plot(pot, current)
            ax[0].plot(pot[before], midded_current[before], linestyle="--", color="black")
            ax[0].plot(pot[after], midded_current[after],linestyle="--", color="black")
            ax[0].plot(sorted_x, sorted_y, lw=2)
            ax[0].plot(pot, CS(pot))
            ax[1].plot(pot, loc["data"])
            plt.show()"""
        else:
             loc["data"] = cls.nondim_i(current)
        
        loc["times"] = times
        #Without a zero_point option the worst case is a flat line at zero, otherwise it is
        #simulated from the requested (e.g. random) parameters, as for the other experiments
        zero_sim_params=_sample_zero_params(experiment_key, cls, _zero_option(loc))
        if zero_sim_params is None:
            loc["zero_sim"]=np.zeros(len(current))
            loc["zero_point"] = sci._utils.RMSE(np.zeros(len(current)), loc["data"])
            return loc
        return _calculate_zero_point(experiment_key, cls, zero_sim_params, loc)