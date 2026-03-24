import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize

#-lambda_sq*V"=D-2*n_i*sinh(V)

L=10
N=1001 # number of points
lambda_sq=1e4
n_i=1
l_dop=1

x=np.linspace(0,L,N)
h=x[1]-x[0] # since they are all equal, i take the first one
control_pts=np.zeros(N+1)
control_pts[0:N]=x-h/2
control_pts[0]=0
control_pts[N]=L

# plt.figure(1)
# plt.plot(x,np.zeros(len(x)),'o')
# plt.plot(control_pts,np.zeros(len(control_pts)),'ro')
# plt.show()

def D(x, L, l_dop):
    sol=np.zeros(len(x))

    sol[(x>=0) & (x<=l_dop)]=1e7
    sol[(x>=L-l_dop) & (x<=L)]=-1e8
    
    return sol

D_cp=D(control_pts,L,l_dop)

def V_bi(D):
    return np.arcsinh(D/(2*n_i)) #Newton starting point

# plt.figure(2)
# plt.plot(x,V_bi(D_cp))
# plt.show()

coeff=lambda_sq/(h**2)
A=np.zeros((N+1,N+1))

for i in range(N+1): # len(control_pts)
    if i == 0:
        A[i,i]=1 # Equation: V_0=Vi(0)

    elif i == N: # index N is element N+1
        A[i,i]=1 # Equation: V_N=Vbi(L)
        
    else:
        A[i,i-1]=-coeff
        A[i,i]=2.0*coeff
        A[i,i+1]=-coeff

def Brhs(V):
    return D_cp-2*n_i*np.sinh(V)

def DBrhs(V):
    return -2*n_i*np.cosh(V)

def F(V):
    fun=np.dot(A,V)-Brhs(V)
    fun[0]=V[0]-V_bi(D_cp)[0]
    fun[-1]=V[-1]-V_bi(D_cp)[-1]
    return fun

def DF(V):
    jac=A-np.diag(DBrhs(V))
    jac[0,:]=0
    jac[0,0]=1
    jac[-1,:]=0
    jac[-1,-1]=1
    return jac

V_eq = optimize.root(F, V_bi(D_cp), jac=DF) #implement
print(V_eq.njev) #3 evaluations, good

# plt.plot(control_pts, V_bi(D_cp), 'r:', label='Initial Guess V_bi')
# plt.plot(control_pts, V_eq.x, 'b-', label='Final Potential V_eq(x)')
# plt.legend()
# plt.grid(True)
# plt.show()


# %%
#Jn=n'-n*V'

n_eq=n_i*np.exp(V_eq.x)

def B(s): #Sharfetter-Gummel
    if s !=0:
        return s/(np.exp(s)-1)
    else:
        return 1

A_Jn=np.zeros((N+1,N+1))
B_Jn=np.zeros(N+1)

for k in range(N+1):
    if k == 0:
        A_Jn[k,k]=1

    elif k == N:
        A_Jn[k,k]=1

    else:
        A_Jn[k,k]=-(B(V_eq.x[k]-V_eq.x[k+1])+B(V_eq.x[k]-V_eq.x[k-1]))
        A_Jn[k,k+1]=B(V_eq.x[k+1]-V_eq.x[k])
        A_Jn[k,k-1]=B(V_eq.x[k-1]-V_eq.x[k])

B_Jn[0]=n_eq[0]
B_Jn[-1]=n_eq[-1]

n=np.linalg.solve(A_Jn,B_Jn)

plt.plot(control_pts, n_eq, 'r:', label='Initial n_eq')
plt.plot(control_pts, n, 'b-', label='electron density')
plt.legend()
plt.grid(True)
plt.show()


# %%
#Jp=-p'-p*V

p_eq=n_i*np.exp(-V_eq.x)

A_Jp=np.zeros((N+1,N+1))
B_Jp=np.zeros(N+1)

for k in range(N+1):
    if k == 0:
        A_Jp[k,k]=1

    elif k == N:
        A_Jp[k,k]=1

    else:
        A_Jp[k,k]=-(B(-V_eq.x[k]+V_eq.x[k+1])+B(-V_eq.x[k]+V_eq.x[k-1]))
        A_Jp[k,k+1]=B(-V_eq.x[k+1]+V_eq.x[k])
        A_Jp[k,k-1]=B(-V_eq.x[k-1]+V_eq.x[k])

B_Jp[0]=p_eq[0]
B_Jp[-1]=p_eq[-1]

p=np.linalg.solve(A_Jp,B_Jp)

plt.plot(control_pts, p_eq, 'r:', label='Initial p_eq')
plt.plot(control_pts, p, 'b-', label='hole density')
plt.legend()
plt.grid(True)
plt.show()

# %%


