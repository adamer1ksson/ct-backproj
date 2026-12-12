import matplotlib.pyplot as plt
import numpy as np
from skimage.data import shepp_logan_phantom
from skimage.transform import iradon, radon, resize
from concurrent.futures import ProcessPoolExecutor


def dft(mat: np.ndarray):
    mat = mat.astype(complex)
    N, M = mat.shape
    omega = np.exp(-1j*2*np.pi/N)
    x = np.array([omega**i for i in range(N)])
    dft_mat = np.column_stack([x**i for i in range(N)])
    return dft_mat @ mat
    
def inv_dft(mat: np.ndarray):
    mat = mat.astype(complex)
    N, M = mat.shape
    omega = np.exp(1j*2*np.pi/N)
    x = np.array([omega**i for i in range(N)])
    inv_dft_mat = (1/N)*np.column_stack([x**i for i in range(N)])
    return inv_dft_mat @ mat

class FBP:
    def __init__(self, sinogram: np.ndarray, theta: np.ndarray, x_dim, y_dim):
        self.sinogram = sinogram
        self.theta = theta
        self.x_dim = x_dim
        self.y_dim = y_dim

        self.N, self.M = self.sinogram.shape

        self.filtered_projection = self._filtered_projection(self.sinogram)

    def _filtered_projection(self, sinogram: np.ndarray) -> np.ndarray:
        padded_sinogram = np.zeros((2*self.N, self.M), dtype=complex)
        padded_sinogram[:self.N, :] = self.sinogram
        padded_sinogram_ft = dft(padded_sinogram)
        k = np.arange(2*self.N)
        ramp = np.minimum(k, 2*self.N-k)/(2*self.N)
        padded_filtered_sinogram_ft = padded_sinogram_ft * ramp[:, None] # Hadamard product
        return inv_dft(padded_filtered_sinogram_ft)[:self.N, :]

    def _calculate_point(self, x: float, y: float) -> float:
        print(x,y)
        x = x-self.N//2
        y = y-self.N//2
        indices = np.round(np.clip(x*np.cos(self.theta) + y*np.sin(self.theta) + self.N//2, 0, self.N-1)).astype(int)
        res = np.sum([self.filtered_projection[indices[i], i] for i in range(self.M)])
        return np.pi*res/self.M

    def _calculate_row(self, x: float, y_dim: int) -> np.ndarray:
        return np.array([self._calculate_point(x,y) for y in range(y_dim)])

    def reconstruct(self) -> np.ndarray:
        with ProcessPoolExecutor() as ex:
            rows = list(ex.map(self._calculate_row, range(self.x_dim), [self.y_dim]*self.x_dim))
        return np.array(rows).astype(float)

    def error(self, image) -> float:
        return 0.0


def main():
    N = 400
    image = resize(shepp_logan_phantom(), (N, N), anti_aliasing=True)
    x_dim, y_dim = image.shape

    theta = np.linspace(0.0, 180, 10*N, endpoint=False)
    sinogram = radon(image, theta=theta, circle=True)

    app = FBP(sinogram, np.deg2rad(theta), x_dim, y_dim)
    image_reconstructed = app.reconstruct()
    plt.figure()
    plt.imshow(image_reconstructed, cmap="gray")
    plt.colorbar()
    plt.show()
    print(np.max(np.abs(image-image_reconstructed)))

if __name__=="__main__":
    main()



