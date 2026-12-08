import matplotlib.pyplot as plt
import numpy as np
from skimage.data import shepp_logan_phantom
from skimage.transform import iradon, radon


class FBP:
    def __init__(self, sinogram):
        self.sinogram = sinogram

    def calculate_point(self):
        pass

    def reconstruct(self) -> np.ndarray:
        return np.array([])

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

def main():
    image = shepp_logan_phantom()

    theta = np.linspace(0.0, 180.0, max(image.shape), endpoint=False)
    sinogram = radon(image, theta=theta, circle=True)

    arr = np.zeros((2,1))
    arr[0] = 0
    arr[1] = 1
    print(disc_ft(arr))

    plt.figure()
    plt.plot(theta, sinogram[:, 0])
    plt.plot(theta, sinogram[:, 100])
    plt.show()
if __name__=="__main__":
    main()
