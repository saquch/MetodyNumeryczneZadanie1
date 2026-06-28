import numpy as np #do macierzy
import matplotlib.pyplot as plt # do rysowania wykresóœ
import time

def zbuduj_macierz(N):
    h = 2.0/(N-1)
    macierz_A = np.zeros((N,N), dtype=float) #żeby każdy element był liczbą zmiennoprzecinkową
    macierz_b = np.zeros(N, dtype=float)
    
    macierz_A[0,0] = 1.0
    macierz_A[N-1,N-1] = 1.0
    macierz_b[0] = 1.0
    macierz_b[N-1] = 1.0

    for i in range (1,N-1):
        macierz_A[i, i-1] = 1.0/(h*h)
        macierz_A[i,i] = -2.0/(h*h)
        macierz_A[i,i+1] = 1.0/(h*h)
    return macierz_A,macierz_b

def rozwiaz_uklad_numpy(A,b):
    u = np.linalg.solve(A, b)
    return u

def gaus_seidel(A, przyb, b, N, tol=1e-6, max_iter=2000):
    #zmniejszyłem dokładność tol z 1e-8 do 1e-6 i max_iter z 10000 do 2000
    """
    przyb  - wektor startowy (przybliżenie początkowe)
    prawa  - prawa strona
    tol       - tolerancja błędu (warunek stopu)
    max_iter  - maksymalna liczba iteracji
    """

    for it in range(max_iter):
        przyb_stare = przyb.copy() 

        for i in range(N):
            suma_lewa = np.dot(A[i, :i], przyb[:i])
            suma_prawa = np.dot(A[i, i+1:], przyb_stare[i+1:])

            przyb[i] = (b[i] - suma_lewa - suma_prawa) / A[i, i]

        err = np.max(np.abs(przyb - przyb_stare))
        if err < tol:
            break

    """
    W komentarzu bo dla dużych N bez sensu (do testowania czy działa było)
    print("Rozwiązanie (Gauss-Seidel):")
    print(przyb)
    print("\n")
    """
    return przyb



def zbuduj_tridiagonalne_wektory(N): #z pomocą ai
    h = 2.0 / (N - 1)
    alpha = 1.0 / (h*h)
    beta  = -2.0 / (h*h)

    a = np.zeros(N, dtype=float)
    b = np.zeros(N, dtype=float)
    c = np.zeros(N, dtype=float)
    d = np.zeros(N, dtype=float)

    b[0] = 1.0
    d[0] = 1.0
    b[-1] = 1.0
    d[-1] = 1.0

    for i in range(1, N-1):
        a[i] = alpha
        b[i] = beta
        c[i] = alpha
        d[i] = 0.0

    return a, b, c, d

def thomas(a, b, c, d): # z pomocą ai
    N = len(d)
    ac = a.copy()
    bc = b.copy()
    cc = c.copy()
    dc = d.copy()

    # eliminacja w przód
    for i in range(1, N):
        m = ac[i] / bc[i-1]
        bc[i] = bc[i] - m * cc[i-1]
        dc[i] = dc[i] - m * dc[i-1]

    # podstawianie wstecz
    u = np.zeros(N, dtype=float)
    u[-1] = dc[-1] / bc[-1]

    for i in range(N-2, -1, -1):
        u[i] = (dc[i] - cc[i] * u[i+1]) / bc[i]

    return u


"""
#W komentarzu bo spowalnia program dla duzych N
N = 5
A, b = zbuduj_macierz(N)

print("Macierz A:\n", A)
print ("Macierz b:\n",b)

print("Rozwiąż układ (za pomocą numpy): \n",rozwiaz_uklad_numpy(A,b))
print("Metoda Gausa-Seidla:\n")
x0 = np.zeros_like(b) # w internecie pisze że kjako pierwsze przyblizenie zwykle bierze sie wektor 0 dlatego to
u_gs = gaus_seidel(A, x0, b, N)


a, b, c, d = zbuduj_tridiagonalne_wektory(5)
u_thomas = thomas(a, b, c, d)
print("Rozwiązanie Thomas:", u_thomas)

"""





tablica_N = [10, 20, 50, 100, 200 , 500, 1000, 2000, 10000,20000,30000, 50000, 100000]
times_solve  = []
times_gs     = []
times_thomas = []

for N in tablica_N:
  
    
    
    a, diag, c, d = zbuduj_tridiagonalne_wektory(N)
    t0 = time.perf_counter()
    u3 = thomas(a, diag, c, d)
    t1 = time.perf_counter()
    times_thomas.append(t1 - t0)

    if N <= 2000: #dodałem te warunki żeby program liczył to w normalnym czasie
        A, b = zbuduj_macierz(N)
        x0 = np.zeros_like(b)

        t0 = time.perf_counter()
        u1 = np.linalg.solve(A, b)
        t1 = time.perf_counter()
        times_solve.append(t1 - t0)
    else:
        times_solve.append(float('nan'))
    if N <= 200: # dodałem bo dla większych N trzeba już strasznie dłguo czekać

        t0 = time.perf_counter()
        u2 = gaus_seidel(A, x0.copy(), b, N)
        t1 = time.perf_counter()
        times_gs.append(t1 - t0)
    else:
        
        times_gs.append(float('nan'))



info_lines = []
for N, t1, t2, t3 in zip(tablica_N, times_solve, times_gs, times_thomas):
    info_lines.append(#f"N={N}: S={t1:.2e}s, GS={t2:.2e}s, T={t3:.2e}s" # zmieniłem żeby czas był łatwiejszy do odczytania
                      f"N={N}: S={t1:.6f}s, GS={t2:.6f}s, T={t3:.6f}s")
tekst = "\n".join(info_lines)


tekst = "\n".join(info_lines)

#pierwsze okno (zmieniłem na 2 okna bo tekst nachodził)
plt.figure()
plt.loglog(tablica_N, times_solve,  'o-', label='rozwiaz_uklad_numpy')
plt.loglog(tablica_N, times_gs,     'o-', label='Gauss-Seidel')
plt.loglog(tablica_N, times_thomas, 'o-', label='Thomas')
plt.xlabel('N (liczba równań)')
plt.ylabel('Czas [s]')
plt.title('Czas działania metod w zależności od N')
plt.legend()
plt.grid(True, which='both')
plt.show()


# drugie okno
plt.figure()
plt.axis('off')  # bez osi
plt.text(0.01, 0.99, tekst, va='top', ha='left', fontsize=8, family='monospace')
plt.title('Czasy metod dla różnych N')
plt.show()