from spekk import Module, ops

from vbeam.geometry.coordinate_systems import polar_to_cartesian


def _unit_direction(azimuth, elevation, convention: str) -> ops.array:
    azimuth, elevation = ops.asarray(azimuth), ops.asarray(elevation)
    polar = ops.stack([azimuth, elevation, ops.ones_like(azimuth + elevation)], axis="az_el_depth")
    return polar_to_cartesian(polar, convention=convention)


class Vector(Module):
    magnitude: float
    direction: ops.array

    def to_array(self) -> ops.array:
        return self.magnitude * self.direction

    @staticmethod
    def from_array(v: ops.array) -> "Vector":
        magnitude = ops.linalg.vector_norm(v, axis="xyz")
        v = v / magnitude
        return Vector(magnitude, v)

    @staticmethod
    def from_angles(
        depth: float | ops.array,
        *,
        azimuth: float | ops.array,
        elevation: float | ops.array,
        convention: str = "el_az",
    ) -> "Vector":
        """Angle convention: see :func:`vbeam.geometry.polar_to_cartesian`."""
        direction = _unit_direction(azimuth, elevation, convention)
        return Vector(depth, direction)


class VectorWithInfiniteMagnitude(Module):
    direction: ops.array

    def to_array(self) -> ops.array:
        raise ValueError(
            "Can not convert a vector with infinite magnitude to an array."
        )

    @staticmethod
    def from_angles(
        *,
        azimuth: float | ops.array,
        elevation: float | ops.array,
        convention: str = "el_az",
    ) -> "Vector":
        """Angle convention: see :func:`vbeam.geometry.polar_to_cartesian`."""
        direction = _unit_direction(azimuth, elevation, convention)
        return VectorWithInfiniteMagnitude(direction)
