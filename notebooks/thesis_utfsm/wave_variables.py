import numpy as np
import xarray as xr
import rioxarray
from rasterio.enums import Resampling

import warnings
np.seterr(divide='ignore', invalid='ignore')
warnings.filterwarnings('ignore', message='invalid value encountered in divide')

def read_swam(path_swam, g=9.81, p = 1025):

    #0. Reading files
    ds = xr.open_zarr(path_swam, consolidated=False)
    ds = ds.rio.write_crs("EPSG:4326")

    # 1. Basic Wave Parameters
    # Calculate root-mean-square wave height (Hrms) from significant wave height (Hsig) assuming a Rayleigh distribution.
    ds['Hrms']  = ds['Hsig'] / np.sqrt(2)
    
    # Calculate energy period (Te) from the smoothed peak period (TPsmoo). 
    # The 0.859 factor assumes a specific spectral shape (like JONSWAP or Pierson-Moskowitz).
    ds['Te']    = ds['TPsmoo'] * 0.859 
    
    # Calculate total wave energy density (E) in kJ/m². 
    # Uses seawater density (rho = 1025 kg/m³) and gravity (g = 9.81 m/s²). Divided by 1000 to convert J to kJ.
    ds['E']     = (p * g / 8) * ds['Hrms']**2 / 1000 

    # 2. Dispersion Relation & Wavenumber Approximation
    # Calculate angular frequency (w).
    w           = 2 * np.pi / ds['Te']
    
    # Fenton's approximation (1988) to calculate the dimensionless wave number (kd).
    # This avoids using an iterative numerical solver (like Newton-Raphson) for the dispersion relation.
    alfa        = (w**2) * (ds['Depth'] / g)
    beta        = alfa * (np.tanh(alfa)**(-1/2))
    beta_safe   = beta.clip(max=50)

    kd_1        = alfa + (beta**2) * (np.cosh(beta_safe)**(-2))
    kd_2        = np.tanh(beta) + beta * (np.cosh(beta_safe)**(-2))
    kd          = kd_1 / kd_2

    # 3. Wave Kinematics
    # Calculate wave length (L) using the energy period and the approximated kd.
    ds['L']     = ((g / (2 * np.pi)) * ds['Te']**2) * np.tanh(kd)
    
    # Calculate wave number (k) using the new wave length.
    k           = 2 * np.pi / ds['L']
    
    # Calculate phase velocity or celerity (c).
    c           = np.sqrt((g / k) * np.tanh(kd))
    
    # Calculate 'n', the adjustment factor for group celerity (tends to 1 in shallow water, 0.5 in deep water).
    x           = 2 * k * ds['Depth']
    x_safe      = x.clip(max=50)
    n           = 0.5 * (1 + x / np.sinh(x_safe))
    
    # Calculate group celerity (Cg), which is the speed at which wave energy travels.
    ds['Cg']    = c * n

    # 4. Wave Energy Flux (Power)
    # Calculate wave energy potential/power (P) in kW/m by multiplying group celerity by wave energy.
    ds['P']     = ds['Cg'] * ds['E'] 

    # 5. Dimensionless Ratios for Wave Transformation
    # Calculate relative depth (mu) to classify water type (deep, intermediate, shallow).
    ds['mu']    = ds['Depth'] / ds['L']
    
    # Calculate steepness ratio (stp) to evaluate wave breaking conditions.
    ds['stp']   = ds['Hsig'] / ds['L']

    # 6. Temporal Coordinates
    # Extract temporal components for easier grouping and statistical analysis later.
    ds.coords["year"]  = ds.time.dt.year
    ds.coords['month'] = ds.time.dt.month
    ds.coords['hour']  = ds.time.dt.hour
    
    return ds


def read_bathymetry(paht_bathemetry, ds_swan, factor=1):
    """
    Reads, clips, and downscales GEBCO bathymetry data to match a 
    higher-resolution version of a reference dataset's spatial grid.
    
    Uses GDAL (via rioxarray) for high-performance bilinear interpolation, 
    and generates a land-sea mask based on the final elevation.
    
    Parameters:
    -----------
    paht_bathemetry : str
        The file path to the raw GEBCO bathymetry NetCDF file.
    ds_swan : xarray.Dataset
        The reference dataset (e.g., SWAN wave model output) used to define 
        the target spatial boundaries and initial grid size.
    factor : int, optional
        The resolution multiplier. Default is 1.
        
    Returns:
    --------
    ds_gebco_exacto : xarray.Dataset
        The high-resolution, interpolated bathymetry dataset including a land-sea mask.
    """
    
    # 1. Load the original bathymetry dataset
    ds_gebco = rioxarray.open_rasterio(paht_bathemetry)
    
    # CRITICAL: Define the Coordinate Reference System (CRS) for GDAL
    # EPSG:4326 is the standard code for unprojected WGS84 Latitude/Longitude
    ds_gebco = ds_gebco.squeeze().drop_vars("band", errors="ignore")
    ds_gebco = ds_gebco.rio.write_crs("EPSG:4326")

    # 2. Extract the exact spatial bounding box from the SWAN reference dataset
    lon_min, lon_max = float(ds_swan.lon.min().values), float(ds_swan.lon.max().values)
    lat_min, lat_max = float(ds_swan.lat.min().values), float(ds_swan.lat.max().values)
    
    n_lon = ds_swan.sizes['lon']
    n_lat = ds_swan.sizes['lat']

    # 3. Rough Spatial Cropping (Memory Optimization)
    # Subsets the global GEBCO dataset using the bounding box + a small margin. 
    # This prevents loading the entire globe into RAM during GDAL interpolation.
    margen = 0.1 
    ds_gebco_clip = ds_gebco.sel(
        x=slice(lon_min - margen, lon_max + margen),
        y=slice(lat_max + margen, lat_min - margen)
    )

    # 4. Define the exact target high-resolution grid
    # Calculates the new grid with 'factor' times more pixels within the same boundaries.
    new_lon = np.linspace(lon_min, lon_max, n_lon * factor)
    new_lat = np.linspace(lat_min, lat_max, n_lat * factor)
    
    # Create a dummy "template" dataset so GDAL knows the exact coordinates to match
    target_ds = xr.Dataset(coords={'x': new_lon, 'y': new_lat})
    target_ds = target_ds.rio.write_crs("EPSG:4326")

    # 5. Exact Alignment and Downscaling (GDAL Interpolation)
    # Rioxarray natively expects spatial dimensions to be named 'x' and 'y'
    # ds_gebco_clip = ds_gebco_clip.rename({'x': 'lon', 'y': 'lat'})
    
    # reproject_match automatically scales, crops, and interpolates to perfectly fit target_ds
    ds_gebco_exacto = ds_gebco_clip.rio.reproject_match(
        target_ds, 
        resampling=Resampling.bilinear
    )
    
    # Rename dimensions back to oceanographic standards ('lon' and 'lat')
    ds_gebco_exacto = ds_gebco_exacto.to_dataset(name='elevation')
    ds_gebco_exacto = ds_gebco_exacto.rename({'x': 'lon', 'y': 'lat'})

    # 6. Create Land-Sea Mask
    # Evaluates elevation < 0 (below sea level).
    # .astype(int) converts True (sea) to 1, and False (land) to 0.
    mask_exacto = (ds_gebco_exacto['elevation'] < 0).astype(int)
    ds_gebco_exacto['mask'] = mask_exacto

    return ds_gebco_exacto

def wave_interpolation(ds_swan, ds_gebco):
    """
    Interpolates SWAN wave model output onto a high-resolution GEBCO bathymetry grid.
    Includes coordinate cleaning, coastal NaN filling (extrapolation), and land-sea masking.
    
    Args:
        ds_swan (xarray.Dataset): The SWAN wave model dataset (e.g., temporal mean).
        ds_gebco (xarray.Dataset): The high-resolution clipped and masked GEBCO dataset.
        
    Returns:
        xarray.Dataset: The SWAN wave data interpolated to the GEBCO resolution and masked.
    """
    
    # 1. Extract the exact start and end coordinates from the SWAN dataset.
    # Using .ravel() ensures this works even if SWAN exported 2D coordinate matrices,
    # and extracting exact endpoints preserves the original orientation (e.g., North to South).
    lon_start = float(ds_swan.lon.values.ravel()[0])
    lon_end   = float(ds_swan.lon.values.ravel()[-1])

    lat_start = float(ds_swan.lat.values.ravel()[0])
    lat_end   = float(ds_swan.lat.values.ravel()[-1])

    # 2. Create clean, perfectly 1D coordinate arrays for the original SWAN grid
    lon_1d_limpio = np.linspace(lon_start, lon_end, ds_swan.sizes['lon'])
    lat_1d_limpio = np.linspace(lat_start, lat_end, ds_swan.sizes['lat'])

    # 3. Create the target high-resolution 1D coordinates based on the GEBCO dataset sizes
    new_lon = np.linspace(lon_start, lon_end, ds_gebco.sizes['lon'])
    new_lat = np.linspace(lat_start, lat_end, ds_gebco.sizes['lat'])

    # 4. Replace the potentially defective 2D SWAN coordinates with our clean 1D arrays
    # This prevents the 'Input DataArray is not 1-D' error during interpolation
    ds_swan = ds_swan.assign_coords(
        lon=("lon", lon_1d_limpio),
        lat=("lat", lat_1d_limpio)
    )

    # (Optional but recommended) Remove old problematic indexes before interpolating.
    # If xarray complains about conflicting indexes, reset_index clears the grid's "memory".
    # ds_swan = ds_swan.reset_index(['lon', 'lat'], drop=True)

    # 5. Coastal Filling / Extrapolation on the Low-Resolution Grid
    # We forward-fill and backward-fill NaNs along both dimensions BEFORE interpolating.
    # This pushes valid offshore wave data towards the coast, eliminating horizontal banding artifacts.
    ds_swan = ds_swan.ffill(dim='lat').bfill(dim='lat')
    ds_swan = ds_swan.ffill(dim='lon').bfill(dim='lon')

    # 6. Execute the Spatial Interpolation
    # Upscales the SWAN dataset to match the dense GEBCO grid using bilinear interpolation.
    ds_swan_hr = ds_swan.interp(
        lon=new_lon, 
        lat=new_lat, 
        method='linear',
        kwargs={"fill_value": "extrapolate"} # Prevents NaNs at the absolute outer boundaries
        # assume_sorted=True  # Left commented out to allow xarray to safely auto-align inverted axes
    )

    # 7. Apply the High-Resolution GEBCO Land-Sea Mask
    # Retains wave data only where the mask equals 1 (Ocean), converting Land to NaNs
    ds_swan_final = ds_swan_hr.where(ds_gebco['mask'] == 1)
    # ds_swan_final = ds_swan_hr
    
    return ds_swan_final