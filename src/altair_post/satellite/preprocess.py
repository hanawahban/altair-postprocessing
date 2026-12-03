"""Turn cached digital numbers into reflectance, temperature and masks."""

from dataclasses import dataclass

import numpy as np
import rasterio

REFLECTIVE = ["blue", "green", "red", "nir", "swir1", "swir2"]


@dataclass
class Scene:
    reflectance: dict       # band name -> float array, NaN where there is no data
    nodata: np.ndarray      # True outside the image
    cloud: np.ndarray       # True for cloud, shadow, cirrus or defective pixels
    water_hint: np.ndarray  # the provider's own water flag, used only for checks
    temperature_k: np.ndarray | None = None

    cloud_method: str = "provider mask"
    cloud_test_area: np.ndarray | None = None  # where cloud is measured; None = everywhere

    @property
    def valid(self):
        return ~(self.nodata | self.cloud)


def sentinel2_offset(baseline, settings):
    """Digital-number offset that must be subtracted for this baseline."""
    if baseline is None:
        raise ValueError("Sentinel-2 scene has no processing baseline")
    return 1000 if float(baseline) >= settings["offset_from_baseline"] else 0


def sentinel2_reflectance(dn, baseline, settings):
    values = (dn.astype(np.float32) - sentinel2_offset(baseline, settings)) / 10000.0
    values[dn == 0] = np.nan
    return values


def landsat_reflectance(dn):
    values = dn.astype(np.float32) * 0.0000275 - 0.2
    values[dn == 0] = np.nan
    return values


def landsat_temperature(dn):
    values = dn.astype(np.float32) * 0.00341802 + 149.0
    values[dn == 0] = np.nan
    return values


def bit_set(qa, bit):
    return (qa >> bit) & 1 == 1


def read_dn(path):
    with rasterio.open(path) as source:
        return {name: source.read(i) for i, name in enumerate(source.descriptions, 1)}


def prepare(dn, sensor, baseline, config, sea=None):
    """sea: True over open water; needed only for old Sentinel-2 baselines."""
    settings = config["satellite"][sensor]
    if sensor == "sentinel2":
        reflectance = {b: sentinel2_reflectance(dn[b], baseline, settings) for b in REFLECTIVE}
        nodata = np.isin(dn["scl"], settings["nodata_classes"])
        cloud = np.isin(dn["scl"], settings["cloud_classes"])
        water = dn["scl"] == settings["water_class"]
        temperature = None
        method, test_area = "provider mask", None
        if float(baseline) < settings["land_cloud_unreliable_below"]:
            if sea is None:
                raise ValueError("old Sentinel-2 scene needs the sea reference mask")
            false_alarm = np.isin(dn["scl"], settings["land_cloud_unreliable_classes"]) & ~sea
            cloud = cloud & ~false_alarm
            method, test_area = "provider mask, bright-land flags ignored", sea
    else:
        method, test_area = "provider mask", None
        reflectance = {b: landsat_reflectance(dn[b]) for b in REFLECTIVE}
        qa = dn["qa"]
        nodata = (qa == 0) | bit_set(qa, settings["qa_fill_bit"])
        cloud = np.zeros(qa.shape, bool)
        for bit in settings["qa_cloud_bits"]:
            cloud |= bit_set(qa, bit)
        water = bit_set(qa, settings["qa_water_bit"])
        temperature = landsat_temperature(dn["thermal"]) if "thermal" in dn else None
    for values in reflectance.values():  # Landsat 7 stripes, edges of swaths
        nodata = nodata | np.isnan(values)
    return Scene(reflectance, nodata, cloud & ~nodata, water & ~nodata & ~cloud, temperature,
                 method, test_area)


def sea_mask(worldcover_path, config):
    """Open water according to the reference map, on the Sentinel-2 grid."""
    code = config["satellite"]["sentinel2"]["sea_reference"]["water_code"]
    return read_dn(worldcover_path)["map"] == code


def load_scene(path, scene, config, sea=None):
    return prepare(read_dn(path), scene["sensor"], scene["baseline"], config, sea)
