import matplotlib.pyplot as plt
import numpy as np
from skimage.data import shepp_logan_phantom
from skimage.transform import iradon, radon, resize
from concurrent.futures import ProcessPoolExecutor

def disc_ft(mat: np.ndarray):
    mat = mat.astype(complex)
    N, M = mat.shape
    for l in range(M):
        arr = mat[:,l]
        mat[:, l] = np.array([np.sum([arr[n]*np.exp(-1j*2*np.pi*k*n/N) for n in range(N)]) for k in range(N)])
    return mat

def inv_disc_ft(mat: np.ndarray):
    mat = mat.astype(complex)
    N, M = mat.shape
    for l in range(M):
        arr = mat[:,l]
        mat[:,l] = np.array([np.sum([arr[k]*np.exp(1j*2*np.pi*k*n/N)/N for k in range(N)]) for n in range(N)])
    return mat

class FBP:
    def __init__(self, sinogram: np.ndarray, theta: np.ndarray):
        self.sinogram = sinogram
        self.theta = theta

        self.N, self.M = self.sinogram.shape

    def _filtered_projection(self, sinogram: np.ndarray) -> np.ndarray:
        padded_sinogram = np.zeros((2*self.N, self.M), dtype=complex)
        padded_sinogram[:self.N, :] = self.sinogram
        padded_sinogram_ft = disc_ft(padded_sinogram)
        k = np.arange(2*self.N)
        ramp = np.minimum(k, 2*self.N-k)/(2*self.N)
        padded_filtered_sinogram_ft = padded_sinogram_ft * ramp[:, None] # Hadamard product
        return inv_disc_ft(padded_filtered_sinogram_ft)[:self.N, :]

    def _calculate_point(self, x: float, y: float) -> float:
        print(x,y)
        x = x-self.N//2
        y = y-self.N//2
        res = 0.0
        filtered_projection = self._filtered_projection(self.sinogram)
        indices = np.round(np.clip(x*np.cos(self.theta) + y*np.sin(self.theta) + self.N//2, 0, self.N-1)).astype(int)
        for i in range(self.M):
            res += filtered_projection[indices[i], i]
        return np.pi*res/self.M

    def _calculate_row(self, x: float, y_dim: int) -> np.ndarray:
        return np.array([self._calculate_point(x,y) for y in range(y_dim)])

    def reconstruct(self, x_dim: int, y_dim: int) -> np.ndarray:
        with ProcessPoolExecutor() as ex:
            rows = list(ex.map(self._calculate_row, range(x_dim), [y_dim]*x_dim))
        return np.array(rows).astype(float)
        # image = np.zeros((x_dim, y_dim))
        # for x in range(x_dim):
        #     for y in range(y_dim):
        #         image[x, y] = self._calculate_point(x, y)
        #         print(f"{x}, {y}")
        # return image

    def error(self, image) -> float:
        return 0.0


def main():
    N = 32
    image = resize(shepp_logan_phantom(), (N, N), anti_aliasing=True)
    x_dim, y_dim = image.shape

    theta = np.linspace(0.0, 180, N, endpoint=False)
    sinogram = radon(image, theta=theta, circle=True)

    app = FBP(sinogram, np.deg2rad(theta))
    image_reconstructed = app.reconstruct(x_dim, y_dim)
    plt.figure()
    plt.imshow(image_reconstructed, cmap="gray")
    plt.colorbar()
    plt.show()

if __name__=="__main__":
    main()



