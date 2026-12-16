"""Local metric frames: move geometry between longitude/latitude and metres.

Every calculation in this library runs in metres, in an azimuthal equidistant
projection centred near the geometry. Within a few tens of kilometres of the
centre, distances and bearings in this frame are within a fraction of a percent
of their true values, which is far finer than a QZSS-EWS ellipse can express.
In the frame, x points east and y points north.
"""

from __future__ import annotations

import numpy as np
import shapely
from pyproj import CRS, Transformer
from shapely.geometry.base import BaseGeometry


class LocalFrame:
    """An azimuthal equidistant projection centred on (lon0, lat0)."""

    def __init__(self, lon0: float, lat0: float) -> None:
        self.lon0 = float(lon0)
        self.lat0 = float(lat0)
        crs = CRS.from_proj4(
            f"+proj=aeqd +lat_0={self.lat0} +lon_0={self.lon0} +datum=WGS84 +units=m +no_defs"
        )
        self._forward = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        self._inverse = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    @classmethod
    def around(cls, geom: BaseGeometry) -> "LocalFrame":
        """A frame centred on a geometry's centroid."""
        centre = geom.centroid
        return cls(centre.x, centre.y)

    def xy(self, lon, lat):
        """Project longitudes and latitudes (scalars or arrays) to metres."""
        return self._forward.transform(lon, lat)

    def lonlat(self, x, y):
        """Unproject metres (scalars or arrays) to longitudes and latitudes."""
        return self._inverse.transform(x, y)

    def to_local(self, geom: BaseGeometry) -> BaseGeometry:
        """Project a longitude/latitude geometry into this frame."""
        return shapely.transform(geom, lambda c: np.column_stack(self._forward.transform(c[:, 0], c[:, 1])))

    def to_lonlat(self, geom: BaseGeometry) -> BaseGeometry:
        """Unproject a geometry in this frame back to longitude/latitude."""
        return shapely.transform(geom, lambda c: np.column_stack(self._inverse.transform(c[:, 0], c[:, 1])))
