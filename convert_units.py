def convert_units(ds):
    var_units = {
        "ra" : (1e3, r"g$\,$kg$^{-1}$"),
        "rl" : (1e3, r"g$\,$kg$^{-1}$"),
        "rt" : (1e3, r"g$\,$kg$^{-1}$"),
        "rc" : (1e3, r"g$\,$kg$^{-1}$"),
        "ri" : (1e3, r"g$\,$kg$^{-1}$"),
        "r_i" : (1e3, r"g$\,$kg$^{-1}$"),
        "rr" : (1e3, r"g$\,$kg$^{-1}$"),
        "ria" : (1e3, r"g$\,$kg$^{-1}$"),
        "rib" : (1e3, r"g$\,$kg$^{-1}$"),
        "rv" : (1e3, r"g$\,$kg$^{-1}$"),
        "lwp" : (1e3, r"g$\,$m$^{-2}$"),
        "cwp" : (1e3, r"g$\,$m$^{-2}$"),
        "rwp" : (1e3, r"g$\,$m$^{-2}$"),
        "all_r_mean" : (1e6, "µm"),
        "all_r_sigma" : (1e6, "µm"),
        "cloud_r_mean" : (1e6, "µm"),
        "cloud_r_sigma" : (1e6, "µm"),
        "rain_r_mean" : (1e6, "µm"),
        "rain_r_sigma" : (1e6, "µm"),
        "na" : (1e-6, r"mg$^{-1}$"),
        "nc" : (1e-6, r"mg$^{-1}$"),
        "nr" : (1e-6, r"mg$^{-1}$"),
        "ni" : (1e-6, r"mg$^{-1}$"),
        "all_r_m6" : (1e18, r"mm$^{6}\,$m$^{-3}$"),
    }

    for var, (m, u) in var_units.items():
        try:
            ds[var] *= m
            ds[var].attrs["units"] = u
        except:
            pass
            
    ds = ds.assign_coords(t=ds.t/3600.)
    ds.t.attrs["units"] = "h"
    ds.t.attrs["long_name"] = "time"
    
    return ds