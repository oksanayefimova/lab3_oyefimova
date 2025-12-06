import numpy as np

def svd(A):
    #symmetric matrices
    s_left = A @ A.T
    s_right = A.T @ A

    eigenvalues_r, V = np.real(np.linalg.eig(s_right)[0]), np.real(np.linalg.eig(s_right)[1])
    eigenvalues_l, U = np.real(np.linalg.eig(s_left)[0]), np.real(np.linalg.eig(s_left)[1])

    order_index_l = eigenvalues_l.argsort()[::-1]
    U = U[:, order_index_l]

    order_index = eigenvalues_r.argsort()[::-1]
    eigenvalues = eigenvalues_r[order_index]
    V = V[:, order_index]

    #computing singular values
    singular_values = np.sqrt(np.abs(eigenvalues))
    mask = singular_values > 1e-6
    singular_values = singular_values[mask]

    #completing sigma
    sigma = np.zeros(np.shape(A))
    a = np.sum(mask)
    sigma[:a, :a] = np.diag(singular_values)

    #checking with ui = Avi/s
    for i in range(a):
        U[:, i] = (1/singular_values[i]) * A @ V[:, i]

    return U, V.T, sigma

#A = np.array([[1, -2],[-1, 2],[1, -2]])
#A = np.array([[1, -1, 1], [-2, 2, -2]])
A = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])

U, Vt, sigma = svd(A)
reconstructed_A = U @ sigma @ Vt
final_result = np.where(abs(reconstructed_A) > 1e-6, reconstructed_A, 0)
print(f"Result:\n {final_result}")