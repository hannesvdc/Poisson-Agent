from abc import ABC, abstractmethod
from typing import Any
import math
import numpy as np


class PDEModel(ABC):
    name: str
    alpha: float
    x_min: float
    x_max: float
    t_final: float = 1.0

    @abstractmethod
    def initial_condition( self, x: np.ndarray ) -> np.ndarray:
        ...

    @abstractmethod
    def forcing( self, x: np.ndarray, t: float ) -> np.ndarray:
        ...

    @abstractmethod
    def left_boundary( self, t: float ) -> float:
        ...

    @abstractmethod
    def right_boundary( self, t: float ) -> float:
        ...

    @abstractmethod
    def exact_solution( self, x: np.ndarray, t: float ) -> np.ndarray:
        ...


class SineDecay(PDEModel):
    """
    Simple sine-decay without forcing and Dirichlet boundary conditions.
    """
    name = "sine_decay"

    def __init__( self, alpha: float = 1.0 ):
        self.alpha = alpha
        self.x_min = 0.0
        self.x_max = 1.0

    def initial_condition( self, x: np.ndarray ) -> np.ndarray:
        return np.sin(np.pi * x)

    def forcing( self, x: np.ndarray, t: float ) -> np.ndarray:
        return 0.0 * x

    def left_boundary( self, t: float ) -> float:
        return 0.0

    def right_boundary( self, t: float ) -> float:
        return 0.0

    def exact_solution(self, x: np.ndarray, t: float ) -> np.ndarray:
        return np.exp( -self.alpha * np.pi**2 * t ) * np.sin( np.pi * x )


class ManufacturedSine(PDEModel):
    """
    Heat equation with sine-forcing. The boundary conditions are Dirichlet.
    """
    name = "manufactured_sine"

    def __init__( self, alpha: float = 1.0 ):
        self.alpha = alpha
        self.x_min = 0.0
        self.x_max = 1.0

    def initial_condition( self, x: np.ndarray ) -> np.ndarray:
        return np.sin( 2.0 * np.pi * x )

    def forcing( self, x: np.ndarray, t: float ) -> np.ndarray:
        return (4.0 * self.alpha * np.pi**2 - 1.0) * math.exp(-t) * np.sin( 2.0 * np.pi * x )

    def left_boundary( self, t: float ) -> float:
        return 0.0

    def right_boundary( self, t: float ) -> float:
        return 0.0

    def exact_solution( self, x: np.ndarray, t: float ) -> np.ndarray:
        return math.exp(-t) * np.sin( 2.0 * np.pi * x )


class GaussianDiffusion(PDEModel):
    """
    Most complex of the three example models. The heat equation with a Gaussian
    forcing term. The analytic solution is also a Gaussian with increasing
    variance and decreasing amplitude. Boundary conditions are the exact
    solution at the boundary points. Then the solution is guaranteed to be a 
    unimodal Gaussian, not a mixture.
    """
    name = "gaussian_diffusion"

    def __init__( self, alpha: float = 1.0 ):
        self.alpha = alpha
        self.x_min = -1.0
        self.x_max = 1.0

        self.sigma0 = 0.2

    def exact_solution( self, x: np.ndarray, t: float ) -> np.ndarray:
        variance = self.sigma0**2 + 2.0 * self.alpha * t
        return self.sigma0 / math.sqrt( variance ) * np.exp( -x**2 / (2.0 * variance) )

    def initial_condition( self, x: np.ndarray ) -> np.ndarray:
        return self.exact_solution( x, 0.0 )

    def forcing( self, x: np.ndarray, t: float ) -> np.ndarray:
        return 0.0*x

    def left_boundary( self, t: float ) -> float:
        return self.exact_solution( np.array([self.x_min]), t )[0]

    def right_boundary( self, t: float ) -> float:
        return self.exact_solution( np.array([self.x_max]), t )[0]