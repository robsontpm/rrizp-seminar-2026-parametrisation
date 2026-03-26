# -*- coding: utf-8 -*-
import sys
import numpy as np

def generate_multi_indices(n, d):
    if n == 1:
        return [[d]]
    indices = []
    for i in range(d, -1, -1):
        for tail in generate_multi_indices(n - 1, d - i):
            indices.append([i] + tail)
    return indices

def get_basis_for_length(n, length):
    basis = []
    d = 0
    while len(basis) < length:
        basis.extend(generate_multi_indices(n, d))
        d += 1
    if len(basis) != length:
        raise ValueError("Invalid length of polynomial coefficients")
    return basis

def parse(content):
    tokens = content.split()
    if not tokens: return None

    lines = content.strip().split('\n')
    lines = [line.strip() for line in lines if line.strip()]

    if len(lines) < 2: return None

    N = int(lines[0].split()[0])
    p_tokens = lines[1].split()
    n = len(p_tokens)
    p = np.array([float(x) for x in p_tokens])

    polys = []
    for i in range(2, len(lines)):
        polys.append(np.array([float(x) for x in lines[i].split()]))

    return N, n, p, polys

def poly_mul(A, B, max_deg):
    C = np.zeros(min(len(A) + len(B) - 1, max_deg + 1))
    for i in range(len(A)):
        for j in range(len(B)):
            if i + j <= max_deg:
                C[i + j] += A[i] * B[j]
    return C

def poly_add(A, B):
    l = max(len(A), len(B))
    C = np.zeros(l)
    C[:len(A)] += A
    C[:len(B)] += B
    return C

def evaluate_poly_series(coeffs, basis, x_series, max_deg):
    val = np.zeros(max_deg + 1)
    for c, exponents in zip(coeffs, basis):
        term = np.zeros(max_deg + 1)
        term[0] = c
        for i, ei in enumerate(exponents):
            for _ in range(ei):
                term = poly_mul(term, x_series[i], max_deg)
        val = poly_add(val, term)
    return val

def evaluate_poly(coeffs, basis, p):
    val = 0.0
    for c, exponents in zip(coeffs, basis):
        term = c
        for xi, ei in zip(p, exponents):
            term *= (xi ** ei)
        val += term
    return val

def evaluate_poly_grad(coeffs, basis, p, n):
    grad = np.zeros(n)
    for c, exponents in zip(coeffs, basis):
        for i in range(n):
            if exponents[i] > 0:
                term = c * exponents[i]
                for j, (xj, ej) in enumerate(zip(p, exponents)):
                    if j == i:
                        term *= (xj ** (ej - 1))
                    else:
                        term *= (xj ** ej)
                grad[i] += term
    return grad

def main():
    content = sys.stdin.read()
    if not content:
        return

    N, n, p, polys = parse(content)
    Df = np.zeros((n, n))

    L_bases = []
    M_bases = []

    for i in range(n):
        L_coeffs = polys[2*i]
        M_coeffs = polys[2*i+1]

        L_basis = get_basis_for_length(n, len(L_coeffs))
        M_basis = get_basis_for_length(n, len(M_coeffs))

        L_bases.append(L_basis)
        M_bases.append(M_basis)

        L_val = evaluate_poly(L_coeffs, L_basis, p)
        M_val = evaluate_poly(M_coeffs, M_basis, p)

        DL_val = evaluate_poly_grad(L_coeffs, L_basis, p, n)
        DM_val = evaluate_poly_grad(M_coeffs, M_basis, p, n)

        Df[i, :] = (DL_val - p[i] * DM_val) / M_val

    evals, evecs = np.linalg.eig(Df)
    real_evals = []
    for j in range(len(evals)):
        if np.isreal(evals[j]) or np.abs(np.imag(evals[j])) < 1e-12:
            lam = np.real(evals[j])
            if np.abs(lam) > 1e-12 and np.abs(np.abs(lam) - 1.0) > 1e-12:
                real_evals.append((lam, j))

    real_evals.sort(key=lambda x: np.abs(x[0]))
    lam, idx = real_evals[0]
    u = np.real(evecs[:, idx])

    u = u / np.linalg.norm(u)
    for i in range(n):
        if np.abs(u[i]) > 1e-12:
            if u[i] < 0:
                u = -u
            break

    J = np.zeros((n, N + 1))
    J[:, 0] = p
    J[:, 1] = u

    for k in range(2, N + 1):
        P_series = [J[i, :k] for i in range(n)]

        c = np.zeros(n)
        M_vals_at_p = np.zeros(n)

        for i in range(n):
            M_eval = evaluate_poly_series(polys[2*i+1], M_bases[i], P_series, k)
            L_eval = evaluate_poly_series(polys[2*i], L_bases[i], P_series, k)

            M_val_p = M_eval[0]
            M_vals_at_p[i] = M_val_p

            P_i_lambda = np.zeros(k)
            for j in range(k):
                P_i_lambda[j] = J[i, j] * (lam ** j)

            term1 = 0.0
            for j in range(1, k):
                term1 += P_i_lambda[j] * M_eval[k - j]

            term2 = p[i] * M_eval[k]
            term3 = -L_eval[k]

            c[i] = term1 + term2 + term3

        E_k = c / M_vals_at_p

        A = Df - (lam ** k) * np.eye(n)
        J_k = np.linalg.solve(A, E_k)
        J[:, k] = J_k

    for i in range(n):
        print(" ".join(["%.17e" % val for val in J[i, :]]))

if __name__ == '__main__':
    main()
