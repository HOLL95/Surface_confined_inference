import unittest
from unittest.mock import patch
import pytest
import Surface_confined_inference as sci
import numpy as np
import os
class TestMultiExperiment:
    def setup_method(self, method):
        experiments_dict={}
        sw_freqs=[65, 75, 85, 100, 115, 125, 135, 145, 150, 175, 200, 300,  400, 500]
        zero_sw={"potential_window":[-0.425-0.15, -0.425+0.15], "thinning":10, "smoothing":20}

        dictionary_list=[
            {'E_start': np.float64(-0.8901199635261801), 'E_reverse': np.float64(-0.0006379235223668012), 'omega': np.float64(3.03471913390979), 'phase': np.float64(6.05269501468929), 'delta_E': np.float64(0.2672159297976847), 'v': np.float64(0.05953326889446427)},
            {'E_start': np.float64(-0.8900244598847762), 'E_reverse': np.float64(-0.0006520099910067856), 'omega': np.float64(9.104193706642272), 'phase': np.float64(5.682042161157082), 'delta_E': np.float64(0.22351633655321063), 'v': np.float64(0.059528212300390126)},
            {'E_start': np.float64(-0.8900404672710482), 'E_reverse': np.float64(-0.0006392975440194792), 'omega': np.float64(15.173686024700986), 'phase': np.float64(5.440366237427825), 'delta_E': np.float64(0.17876387449314424), 'v': np.float64(0.05953022016638514)},
        ]
        FT_options=dict(Fourier_fitting=True,
                        Fourier_window="hanning",
                        top_hat_width=0.25,
                        Fourier_function="abs",
                        Fourier_harmonics=list(range(3, 10)), 
                        dispersion_bins=[30],
                        optim_list=["E0","k0","gamma","Ru", "Cdl","alpha"])
        self.boundaries={
            "E0":[-0.6, -0.3],
            "k0":[1e-3, 1000],
            "gamma":[1e-11, 1e-10],
            "Ru":[1e-3, 1000],
            "Cdl":[1e-6, 5e-4],
            "CdlE1":[-1e-2, 1e-2],
            "CdlE2":[-1e-3, 1e-3],
            "CdlE3":[-1e-4, 1e-4],
            "alpha":[0.4, 0.6]
        }
        zero_ft=[-0.425, 100, 8e-11,100, 1.8e-4,0.5]
        directions=["anodic","cathodic"]
        directions_dict={"anodic":{"Estart":-0.8, "Estop":0},"cathodic":{"Estart":0, "Estop":-0.8}}
        sw_options=dict(square_wave_return="net", dispersion_bins=[30], optim_list=["E0","k0","gamma","alpha"])
        for i in range(0, len(sw_freqs)):

            for j in range(0, len(directions)):
                params={"omega":sw_freqs[i],
                "Estep":5e-3,#abs(pot[1]-pot[0]),
                "Eamp":5e-3,
                "sampling_factor":200,
                "Estart":directions_dict[directions[j]]["Estart"],
                "Estop":directions_dict[directions[j]]["Estop"]}
                experiments_dict=sci.construct_experimental_dictionary(experiments_dict, {**{"Parameters":params}, **{"Options":sw_options}, "Zero_params":zero_sw}, "SWV","{0}_Hz".format(sw_freqs[i]), directions[j])
        labels=["3_Hz", "9_Hz", "15_Hz"]
        self.common={
            "Temp":278,
            "area":0.036,
            "Surface_coverage":1e-10

        }
        for i in range(0, len(labels)):
            experiments_dict=sci.construct_experimental_dictionary(experiments_dict, {**{"Parameters":dictionary_list[i]}, **{"Options":FT_options}, "Zero_params":zero_ft}, "FTACV", labels[i], "280_mV")
        self.experiments_dict=experiments_dict
        self.group_list=[
           {"experiment":"FTACV",  "type":"ts", "numeric":{"Hz":{"lesser":10}, "mV":{"equals":280}}, "scaling":{"divide":["omega", "delta_E"]}},
           {"experiment":"FTACV", "type":"ft", "numeric":{"Hz":{"lesser":10}, "mV":{"equals":280}}, "scaling":{"divide":["omega", "delta_E"]}}, 
            {"experiment":"FTACV", "type":"ts", "numeric":{"Hz":{"equals":15}, "mV":{"equals":280}}, "scaling":{"divide":["omega", "delta_E"]}},
            {"experiment":"FTACV", "type":"ft", "numeric":{"Hz":{"equals":15}, "mV":{"equals":280}}, "scaling":{"divide":["omega", "delta_E"]}},
             {"experiment":"SWV", "match":["anodic"], "type":"ts", "scaling":{"divide":["omega"]}}, 
            {"experiment":"SWV", "match":["cathodic"], "type":"ts", "scaling":{"divide":["omega"]}}, 
        ]
        cwd=os.getcwd()
        if "Surface_confined_inference/tests" in cwd:
            loc=os.path.join("testdata", "multi")
            files=os.listdir(loc)
        else:
            loc=os.path.join("tests","testdata", "multi")
            files=os.listdir(loc)
        self.files=[os.path.join(loc, x) for x in files]
    def test_initialisation(self):
        cls=sci.MultiExperiment(self.experiments_dict, common=self.common, synthetic=True, normalise=True, boundaries=self.boundaries)
        assert len(cls._all_harmonics)==7
        assert cls.normalise==True
        assert cls.boundaries["k0"][0]==1e-3
        assert len(cls.class_keys)==31
    def test_grouping(self):
        cls=sci.MultiExperiment(self.experiments_dict, common=self.common, synthetic=True, normalise=True, boundaries=self.boundaries)
        cls.group_list=self.group_list
        keys=[
            "experiment:FTACV-type:ts-lesser:10Hz-equals:280mV", 
            "experiment:FTACV-type:ft-lesser:10Hz-equals:280mV", 
            "experiment:FTACV-type:ts-equals:15Hz-equals:280mV",
            "experiment:FTACV-type:ft-equals:15Hz-equals:280mV",
            "experiment:SWV-type:ts-match:anodic",
            "experiment:SWV-type:ts-match:cathodic"]
        lengths=[2, 2, 1, 1, 14, 14]
        lendict=dict(zip(keys, lengths))
        for key in keys:
            assert key in cls._grouping_keys
            assert len(cls.group_to_class[key])==lendict[key]
    def test_file_loading(self,):
        cls=sci.MultiExperiment(self.experiments_dict, common=self.common, synthetic=True, normalise=True, boundaries=self.boundaries)
        cls.group_list=self.group_list
        cls.file_list=self.files    
    def test_evaluation(self):
        cls=sci.MultiExperiment(self.experiments_dict, common=self.common, synthetic=True, normalise=True, boundaries=self.boundaries)
        cls.group_list=self.group_list
        cls.file_list=self.files  
        sim_dict=dict(zip(["E0","k0","gamma","Ru", "Cdl","alpha"],  [-0.45, 35, 8e-11, 500,1.25e-4, 0.55]))
        sim_params=[sci._utils.normalise(sim_dict[x], self.boundaries[x]) for x in cls._all_parameters]
        simulations=cls.evaluate(sim_params)
        for ckey in cls.class_keys:
            assert sci._utils.RMSE(cls.classes[ckey]["data"], simulations[ckey])<1e-2
    def test_saving_and_loading(self):
        cls=sci.MultiExperiment(self.experiments_dict, common=self.common, synthetic=True, normalise=True, boundaries=self.boundaries)
        cls.group_list=self.group_list
        cls.file_list=self.files  
        cls.save_class(include_data=True)
        loaded_class=sci.BaseMultiExperiment.from_directory("saved")
        assert loaded_class.normalise==True
        sim_dict=dict(zip(["E0","k0","gamma","Ru", "Cdl","alpha"],  [-0.45, 35, 8e-11, 500,1.25e-4, 0.55]))
        sim_params=[sci._utils.normalise(sim_dict[x], self.boundaries[x]) for x in loaded_class._all_parameters]
        simulations=loaded_class.evaluate(sim_params)
        for ckey in loaded_class.class_keys:
            assert sci._utils.RMSE(loaded_class.classes[ckey]["data"], simulations[ckey])<1e-2
    def test_resample_zero_points(self):
        for label in ["3_Hz", "9_Hz", "15_Hz"]:
            self.experiments_dict["FTACV"][label]["280_mV"]["Zero_params"]="random"
        cls=sci.MultiExperiment(self.experiments_dict, common=self.common, synthetic=True, normalise=True, boundaries=self.boundaries)
        cls.group_list=self.group_list
        cls.file_list=self.files
        ftacv_keys=["FTACV-3_Hz-280_mV","FTACV-9_Hz-280_mV","FTACV-15_Hz-280_mV"]
        assert cls.randomised_zero_point_keys==ftacv_keys
        assert cls.resample_zero_points(seed=0)==ftacv_keys
        first={x:cls.classes[x]["zero_point"] for x in ftacv_keys}
        swv_first={x:cls.classes[x]["zero_point"] for x in cls.class_keys if x not in ftacv_keys}
        #Same seed reproduces the draw, a different seed doesn't
        cls.resample_zero_points(seed=0)
        assert first=={x:cls.classes[x]["zero_point"] for x in ftacv_keys}
        cls.resample_zero_points(seed=1)
        second={x:cls.classes[x]["zero_point"] for x in ftacv_keys}
        for key in ftacv_keys:
            assert first[key]!=second[key]
        #Experiments without a random zero point are untouched
        assert swv_first=={x:cls.classes[x]["zero_point"] for x in cls.class_keys if x not in ftacv_keys}
        #Each experiment is drawn independently of the others
        draws={x:set() for x in ftacv_keys}
        for seed in range(0, 5):
            cls.resample_zero_points(seed=seed)
            for key in ftacv_keys:
                draws[key].add(cls.classes[key]["zero_point"])
        for key in ftacv_keys:
            assert len(draws[key])==5
    def test_file_matching_is_exact(self):
        from Surface_confined_inference._core._MultiExperiment._FileReader import _match_files, _process_data
        files=["/d/SWV_anodic_-0.2_to_0.4_V_25.0_Hz_set2.txt",
               "/d/SWV_anodic_-0.2_to_0.4_V_5.0_Hz_set2.txt",
               "/d/SWV_anodic_-0.2_to_0.4_V_45.0_Hz_set2.txt",
               "/d/SWV_anodic_-0.2_to_0.25_V_5_Hz_set1.txt",
               "/d/SWV_anodic_-0.2_to_0.25_V_35_Hz_set1.txt",
               "/d/SWV_anodic_-0.2_to_0.25_V_35_Hz_set10.txt"]
        assert _match_files(["SWV", "5.0_Hz", "anodic", "set2"], files)==[files[1]]
        assert _match_files(["SWV", "5_Hz", "anodic", "set1"], files)==[files[3]]
        assert _match_files(["SWV", "35_Hz", "anodic", "set1"], files)==[files[4]]
        #A key that genuinely matches more than one file is an error, rather than first-come-first-served
        cls=sci.MultiExperiment(self.experiments_dict, common=self.common, synthetic=True, normalise=True, boundaries=self.boundaries)
        key="FTACV-3_Hz-280_mV"
        matching=[x for x in self.files if os.path.basename(x)=="FTACV-3_Hz-280_mV.txt"]
        duplicate=[os.path.join(os.path.dirname(matching[0]), "copy_FTACV-3_Hz-280_mV.txt")]
        with pytest.raises(ValueError, match="More than one file"):
            _process_data(matching+duplicate, {key:cls.classes[key]}, [key])
    def test_log_fourier_function(self):
        t=np.linspace(0, 10, 20000)
        rng=np.random.default_rng(0)
        noise=1e-3
        x=sum(np.sin(2*np.pi*4*h*t)/h**3 for h in range(1, 10))+noise*rng.standard_normal(len(t))
        kwargs=dict(Fourier_window="hanning", top_hat_width=0.25, Fourier_harmonics=list(range(4, 10)))
        floor=sci.estimate_Fourier_noise_floor(t, x, **kwargs)
        #Median magnitude of complex gaussian noise after a Hanning window
        expected=noise*np.sqrt(np.sum(np.hanning(len(t))**2)/2)*np.sqrt(2*np.log(2))
        assert abs(floor/expected-1)<0.2
        logged=sci.top_hat_filter(t, x, Fourier_function="log", Fourier_log_floor=floor, **kwargs)
        freqs=np.fft.fftfreq(len(t), t[1]-t[0])
        Yc=np.fft.fft(x*np.hanning(len(t)))
        #Windows are centred on the fundamental detected from the spectrum, as in top_hat_filter
        fundamental=abs(freqs[np.where(Yc==max(Yc))])[0]
        assert abs(fundamental-4)<0.2
        inside=np.zeros(len(t), dtype=bool)
        for h in range(4, 10):
            inside|=(freqs>(h-0.25)*fundamental) & (freqs<(h+0.25)*fundamental)
        assert np.all(logged[~inside]==0)
        assert np.allclose(logged[inside], np.log10(np.abs(Yc[inside])+floor))
    def test_log_fourier_multiexperiment(self):
        for label in ["3_Hz", "9_Hz", "15_Hz"]:
            loc=self.experiments_dict["FTACV"][label]["280_mV"]
            loc["Options"]=dict(loc["Options"], Fourier_function="log")
        cls=sci.MultiExperiment(self.experiments_dict, common=self.common, synthetic=True, normalise=True, boundaries=self.boundaries)
        cls.group_list=self.group_list
        cls.file_list=self.files
        for key in ["FTACV-3_Hz-280_mV","FTACV-9_Hz-280_mV","FTACV-15_Hz-280_mV"]:
            c=cls.classes[key]
            assert c["class"].Fourier_log_floor is not None and c["class"].Fourier_log_floor>0
            assert np.all(np.isfinite(c["FT"])) and np.any(c["FT"]!=0)
            assert np.isfinite(c["zero_point_ft"])
    def test_gamma_decay(self, tmp_path):
        cls=sci.MultiExperiment(self.experiments_dict, common=self.common, synthetic=True, normalise=True, boundaries=self.boundaries)
        cls.group_list=self.group_list
        cls.seperated_parameters={"gamma":[[0, 1, 2, 3], [4, 5]]}
        values={x:0.5 for x in cls._all_parameters}
        no_decay=cls._manager.parse_input(values)
        cls.SWV_gamma_decay=True
        assert "gamma_2_decay" in cls._all_parameters
        assert "gamma_1_decay" not in cls._all_parameters
        values["gamma_2_decay"]=0
        assert cls._manager.parse_input(values)==no_decay
        values["gamma_2_decay"]=0.5
        decayed=cls._manager.parse_input(values)
        def gamma(params, key):
            c=cls.classes[key]["class"]
            return dict(zip(c.optim_list, c.change_normalisation_group(params[key], "un_norm")))["gamma"]
        for direction in ["anodic", "cathodic"]:
            assert np.isclose(gamma(decayed, f"SWV-65_Hz-{direction}"), gamma(no_decay, f"SWV-65_Hz-{direction}"))
            assert np.isclose(gamma(decayed, f"SWV-500_Hz-{direction}"), 0.5*gamma(no_decay, f"SWV-500_Hz-{direction}"))
            assert np.isclose(gamma(decayed, f"SWV-150_Hz-{direction}"), (1-0.5*(150-65)/(500-65))*gamma(no_decay, f"SWV-150_Hz-{direction}"))
        #FTACV experiments are untouched
        assert decayed["FTACV-3_Hz-280_mV"]==no_decay["FTACV-3_Hz-280_mV"]
        #The option survives saving and loading
        cls.save_class(dir_path=str(tmp_path), include_data=False)
        loaded=sci.BaseMultiExperiment.from_directory(str(tmp_path))
        assert loaded._internal_options.SWV_gamma_decay==True
        assert "gamma_2_decay" in loaded._all_parameters
        #...and is undone by turning it off
        cls.SWV_gamma_decay=False
        assert "gamma_2_decay" not in cls._all_parameters
if __name__ == '__main__':
    unittest.main()
    #v=TestMultiExperiment()
    #v.setup_method(None)
    #v.test_evaluation()
    #v.test_grouping()