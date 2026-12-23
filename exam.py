import numpy as np

x = np.array([0, 1, 2, 3, 4])
y = np.array([1, 3, 4, 6, 7])

A = np.vstack([np.ones_like(x), x]).T
ATA = A.T @ A
ATy = A.T @ y
print("A^T A=\n", ATA)
print("A^T y =", ATy)

coeffs, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
a, b = coeffs
print(f"a = {a:.6f}, b = {b:.6f}")

e = y - (a + b * x)
sse= np.sum(e**2)
print("остатки е = ", np.round(e, 6))
print(f"SSE = {sse:.6f}")

cound_num = np.linalg.cond(ATA)
print(f"cound_2(A^T A) = {cound_num:.6f}")
