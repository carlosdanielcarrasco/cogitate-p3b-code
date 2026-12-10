"""Time-window definitions shared by Figure 1 maps and waveforms."""
import numpy as np

PEAK_SEARCH_MS = (250,1000)


def half_max_window(times, target_difference):
    """Find the contiguous half-height window around the positive late target peak."""
    mean = target_difference.mean(axis=0)
    candidates = np.flatnonzero((times>=PEAK_SEARCH_MS[0]) & (times<=PEAK_SEARCH_MS[1]))
    peak = candidates[np.argmax(mean[candidates])]
    half = mean[peak]/2
    left = np.flatnonzero(mean[:peak]<half)
    right = np.flatnonzero(mean[peak+1:]<half)+peak+1
    if half<=0 or not len(left) or not len(right):
        raise ValueError("The positive late peak has no bounded half-maximum window")
    edges = []
    for index in (left[-1],right[0]-1):
        fraction = (half-mean[index])/(mean[index+1]-mean[index])
        edges.append(float(times[index]+fraction*(times[index+1]-times[index])))
    return dict(peak_ms=float(times[peak]),peak_amplitude=float(mean[peak]),window_ms=edges)


def interval_mean(times, signals, bounds):
    """Integrate participant traces over precisely the plotted interval."""
    start,end = bounds
    inside = (times>start) & (times<end)
    edges = []
    for edge in bounds:
        left = np.searchsorted(times,edge,side="right")-1
        fraction = (edge-times[left])/(times[left+1]-times[left])
        edges.append((1-fraction)*signals[...,left:left+1]+fraction*signals[...,left+1:left+2])
    clock = np.r_[start,times[inside],end]
    values = np.concatenate((edges[0],signals[...,inside],edges[1]),axis=-1)
    return np.trapezoid(values,x=clock,axis=-1)/(end-start)


