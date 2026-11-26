import copy

import numpy as np


def _harmonic_window_mask(frequencies, fundamental, harmonics, width):
    """
    Boolean mask of the positive-frequency bins within +/- width*fundamental of each of `harmonics`
    """
    mask=np.zeros(len(frequencies), dtype=bool)
    for h in harmonics:
        mask|=(frequencies>(h-width)*fundamental) & (frequencies<(h+width)*fundamental)
    return mask
def estimate_Fourier_noise_floor(times, time_series, **kwargs):
    """
    Estimate the noise level of a Fourier spectrum, for use as `Fourier_log_floor`.

    Args:
        times (list): list of timepoints with constant dt
        time_series (list): list of current values at times
        **kwargs: the same Fourier options as `top_hat_filter` (Fourier_window, top_hat_width, Fourier_harmonics)
    Returns:
        float: median |FT| over the bins between harmonics (from harmonic min-1 to max+1), excluding the
                +/- top_hat_width window around every integer harmonic. Computed with the same windowing and
                fundamental detection as `top_hat_filter`, so it is on the same scale as its output.
    """
    time_series=np.asarray(time_series)
    if kwargs.get("Fourier_window", False)=="hanning":
        time_series=np.multiply(time_series, np.hanning(len(time_series)))
    filter_val=kwargs.get("top_hat_width", 0.5)
    if "Fourier_harmonics" not in kwargs:
        raise Exception("Need to define the harmonics you want to extract!")
    harmonics=list(kwargs["Fourier_harmonics"])
    frequencies = np.fft.fftfreq(len(time_series), times[1] - times[0])
    Y = np.fft.fft(time_series)
    true_harm=abs(frequencies[np.where(Y==max(Y))])[0]
    lower=max(min(harmonics)-1, 0)
    upper=max(harmonics)+1
    span=(frequencies>lower*true_harm) & (frequencies<upper*true_harm)
    all_windows=_harmonic_window_mask(frequencies, true_harm, range(lower, upper+1), filter_val)
    gaps=span & ~all_windows
    if not np.any(gaps):
        raise ValueError("No frequency bins between harmonics to estimate the noise floor from - top_hat_width is too large")
    return float(np.median(np.abs(Y[gaps])))
def top_hat_filter(times, time_series, **kwargs):
    """
    Args:
        times (list): list of timepoints with constant dt
        time_series (list): list of current values at times
    Returns:
        (list): list of filtered Fourier transform values
    The function extracts and returns positive harmonics in the form of the Fourier transform. The harmonics selected are dependent on the value
    of the `_internal_options.Fourier_harmonics` value, which is a list of increasing but not necessarily consecutive values. There are a number
    of ways in which the Fourier values can be returned, which is controlled by the `_internal_options.Fourier_function` value
    """
    if "Fourier_window" not in kwargs:
        kwargs["Fourier_window"]=False
    L = len(time_series)
    window = np.hanning(L)
    if kwargs["Fourier_window"] == "hanning":
        time_series = np.multiply(time_series, window)
    if "top_hat_width" not in kwargs:
        filter_val = 0.5
    else:
        filter_val=kwargs["top_hat_width"]
    if "Fourier_harmonics" in kwargs:
        harmonic_range=kwargs["Fourier_harmonics"]
    else:
        raise Exception("Need to define the harmonics you want to extract!")
    if "Fourier_function" not in kwargs:
        kwargs["Fourier_function"]="abs"
    frequencies = np.fft.fftfreq(len(time_series), times[1] - times[0])
    Y = np.fft.fft(time_series)

    true_harm=abs(frequencies[np.where(Y==max(Y))])[0]
    top_hat = copy.deepcopy(Y)
    if kwargs["Fourier_function"]=="log":
        #Always per-harmonic windows: in log space the noise between consecutive harmonics
        #would otherwise carry as much weight as the harmonics themselves
        floor=kwargs.get("Fourier_log_floor", None)
        if floor is None:
            floor=np.finfo(float).tiny
        mask=_harmonic_window_mask(frequencies, true_harm, harmonic_range, filter_val)
        log_results=np.zeros(len(Y))
        log_results[mask]=np.log10(np.abs(Y[mask])+floor)
        return log_results

    if sum(np.diff(harmonic_range)) != len(harmonic_range) - 1:
        results = np.zeros(len(top_hat), dtype=complex)
        for i in range(0, len(harmonic_range)):

            true_harm_n = true_harm * harmonic_range[i]
            index = tuple(
                np.where(
                    (frequencies < (true_harm_n + (true_harm * filter_val)))
                    & (frequencies > true_harm_n - (true_harm * filter_val))
                )
            )
            filter_bit = top_hat[index]
            results[index] = filter_bit
    else:
        results = np.zeros(len(top_hat), dtype=complex)
        if kwargs["Fourier_function"]=="inverse":
            indexes=[-1,1]
        else:
            indexes=[1]
        for j in indexes:
            spectrum_range=[(harmonic_range[0] * true_harm*j) - (j*true_harm * filter_val),
                            (harmonic_range[-1] * true_harm*j) + (j*true_harm * filter_val)]

            freq_idx_1 = tuple(
                np.where((frequencies > min(spectrum_range)) & (frequencies < max(spectrum_range)))
            )
            likelihood_1 = top_hat[freq_idx_1]
            
            results[freq_idx_1] = likelihood_1
       
    if kwargs["Fourier_function"]== "abs":
        return abs(results)
    elif kwargs["Fourier_function"]== "imag":
        return np.imag(results)
    elif kwargs["Fourier_function"]== "real":
        return np.real(results)
    elif kwargs["Fourier_function"]== "composite":
        comp_results = np.append(np.real(results), np.imag(results))
        return comp_results
    elif kwargs["Fourier_function"]== "inverse":
        return np.real(np.fft.ifft(results))
