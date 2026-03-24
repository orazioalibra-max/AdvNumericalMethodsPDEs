import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy.interpolate import griddata

##################################################
######## Resolution of the problem       #########
######## -Delta u + u =f on (0,1)x(0,1)  #########
######## with P1 finite elements         #########
##################################################

# Second member
def f(x,y): 
    return (np.pi**2)*np.sin(np.pi*x/2)*np.sin(np.pi*y/2) + np.sin(np.pi*x/2)*np.sin(np.pi*y/2)

# Exact solution
def u_exact(x,y):
    return np.sin(np.pi*x/2)*np.sin(np.pi*y/2)

# Triangle area from the coordinates of the 3 vertices (p=[x1 y1;x2 y2;x3 y3])
def compute_area_triangle(p):
    p=np.transpose(p)
    return abs(((p[0,1]*p[1,2]-p[1,1]*p[0,2])-(p[0,0]*p[1,2]-p[1,0]*p[0,2])+(p[0,0]*p[1,1]-p[1,0]*p[0,1]))/2)

# mat(i,j)=\int (grad phi_i . grad phi_j)
def stiffness_matrix(p,area):
    b=np.zeros((3,2))    
    
    b[0,0]=p[1,1]-p[2,1]
    b[1,0]=p[2,1]-p[0,1]
    b[2,0]=p[0,1]-p[1,1]
    
    b[0,1]=p[2,0]-p[1,0]
    b[1,1]=p[0,0]-p[2,0]
    b[2,1]=p[1,0]-p[0,0]
    
    mat=np.zeros((3,3))
    for i in range(3):
        for j in range(i,3):
            mat[i,j]=b[i,0]*b[j,0]+b[i,1]*b[j,1]
            mat[j,i]=mat[i,j]
    mat=mat/(4*area)
    return mat

# mat(i,j) = \int (phi_i phi_j)
def mass_matrix(area):
    mat=np.zeros((3,3))

    for i in range(3):
        for j in range(i,3):
            if i == j:
                mat[i,j]=area/6
            else:
                mat[i,j]=area/12
                mat[j,i]=mat[i,j]
    return mat

# vec(i) = \int (f phi_i)
def second_member(f,area):
    vec=np.zeros(3)
    for i in range(len(f)):
        vec[i]=sum(f)*area/9
    return vec

# Degree of freedom numerotation (-1 if a Dirichlet condition is imposed to the node)
def dof_definition(n,n_pt_boundary,pt_boundary):
    dof=-np.ones(n, dtype=int)

    j=0
    l=0
    for i in range(n):
        if (j<=n_pt_boundary and i==pt_boundary[j,0]):
            if (pt_boundary[j,1] in [2,3]):
                dof[i]=l
                l+=1
            j+=1 #skip, still -1
        else:
            dof[i]=l
            l+=1
            
    
    return dof, l

# Extension of the solution at the Dirichlet nodes
def dirichlet_treatment(u,n,dof):
    u_new=np.zeros(n)
    
    for i in range(n):
        if dof[i]==-1:
            u_new[i]=0.0
        else:
            u_new[i]=u[dof[i]] 

    return u_new


# Read a file
def read_file(name,nb_col):
    my_file=open(name,"r")
    nb_line=0
    while my_file.readline():
        nb_line+=1
    my_file.close()

    my_file=open(name,"r")
    vect_full=my_file.read()
    my_file.close()

    vect=np.zeros((nb_line,nb_col))

    for i in range(nb_line):
        line = vect_full.split("\n")[i]
        line = line.split("\t")

        for j in range(nb_col):
            vect[i,j]=float(line[j])
            
    return  vect,nb_line



################################################################
#################  program  ####################################
################################################################

# Recover the mesh
pt,nb_pt=read_file("nodes.txt",2)

t,nb_elem=read_file("triangles.txt",3)
t=t.astype(int)-1 # -1 to start the numbering at 0 (instead of 1)

boundary_pt,nb_boundary_pt=read_file("boundaries.txt",2)
boundary_pt=boundary_pt.astype(int)
boundary_pt[:,0]-=1


# Define the degrees of freedom
[dof,nb_dof]=dof_definition(nb_pt,nb_boundary_pt,boundary_pt)
print('check nb_dof',nb_dof,nb_pt-nb_boundary_pt)

# Build the matrices making a loop on triangles
A=np.zeros((nb_dof,nb_dof))
B=np.zeros(nb_dof)
for elem in range(nb_elem):
    # Triangle informations
    pt_triangle=np.zeros((3,2))
    f_triangle=np.zeros(3)
    for i in range(3):
        pt_triangle[i,:]=pt[t[elem,i],:]
        f_triangle[i]=f(pt_triangle[i,0],pt_triangle[i,1])     
    area_triangle=compute_area_triangle(pt_triangle)    

    # Elementary matrix building
    A1_elem=stiffness_matrix(pt_triangle,area_triangle)
    A2_elem=mass_matrix(area_triangle)
    B_elem=second_member(f_triangle,area_triangle)
    
    # Matrix assembling
    for i in range(3):
        dof1=dof[t[elem,i]]
        if (dof1 != -1):
            B[dof1]+=B_elem[i]
            for j in range(3):
                dof2=dof[t[elem,j]]
                if (dof2 != -1):
                    A[dof1,dof2]+=A1_elem[i,j]+A2_elem[i,j]
     
# Solve the linear system
resu=np.zeros(nb_dof)
resu=np.linalg.solve(A,B)

# Take into account the dirichlet condition 
resu_approx=dirichlet_treatment(resu,nb_pt,dof)


############ Plot the solutions ############
# discretization plot
Lx=np.max(pt[:,0])
Nx=501
pasx=Lx/(Nx-1)
x=np.linspace(0,Lx,Nx)

Ly=np.max(pt[:,1])
Ny=501
pasy=Ly/(Ny-1)
y=np.linspace(0,Ly,Ny)

[ynew,xnew]=np.meshgrid(y,x)

# numerical solution
grid_uapprox=griddata(pt,resu_approx,(xnew,ynew),method='linear')

fig = plt.figure()
ax = fig.add_subplot(projection = '3d')
ax.plot_surface(xnew,ynew,grid_uapprox,cmap=cm.coolwarm)

# exact solution
resu_exact=np.zeros(nb_pt)
resu_exact=u_exact(pt[:,0],pt[:,1])
grid_uexact=griddata(pt,resu_exact,(xnew,ynew),method='linear')

fig = plt.figure()
ax = fig.add_subplot(projection = '3d')
ax.plot_surface(xnew,ynew,grid_uexact,cmap=cm.coolwarm)

plt.show()


