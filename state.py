from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class GaussianState:
    mean: np.ndarray # (n, 1)
    cov: np.ndarray # (n, n)

    def __post_init__(self):
        # Convert to np array of floats
        try:
            self.mean = np.array(self.mean, dtype=np.float64)
            self.cov = np.array(self.cov, dtype=np.float64)
        except Exception:
            print('Failed to convert mean or cov to np array of type np.float64')

        # Mean is of shape (n, 1)
        if self.mean.ndim != 2:
            raise ValueError(f'mean must be 2 dimensions, got {self.mean.ndim}')
        
        n = self.mean.shape[0]

        if self.mean.shape[1] != 1:
            raise ValueError(f'Expected shape ({n},1), got shape {self.mean.shape}')

        # Covariance is of shape (n, n)
        if self.cov.ndim != 2:
            raise ValueError(f'cov must be 2 dimensions, got {self.cov.ndim}')
        
        if self.cov.shape != (n, n):
            raise ValueError(f'Expected shape ({n}, {n}), got {self.cov.shape}')
        
        # Covariance must be symmetric
        if not np.allclose(self.cov, self.cov.T):
            raise ValueError('cov must be symmetric')
        
    
    @property
    def dim(self) -> int:
        return self.mean.shape[0]
    

